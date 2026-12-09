"""End-to-end run: load, profile, contract, split, fit, choose, calibrate, price, segment, monitor, report."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from . import (
    calibration,
    charts,
    contract,
    costs,
    metrics,
    models,
    monitor,
    profile,
    segments,
    service,
    splits,
    warehouse,
)
from .config import BOOTSTRAP, ONE_SE_ORDER, PROTECTED, SEED, SEGMENT_COLUMNS, Economics, Paths, SplitConfig

log = logging.getLogger("duecheck")
VERSION = "0.1.0"


def load(paths: Paths, frame: pd.DataFrame | None = None, source: str = "", digest: str = ""):
    con = warehouse.connect(paths.warehouse)
    if frame is None:
        from .fetch import sha256

        frame = warehouse.read_workbook(paths.raw_file)
        source, digest = str(paths.raw_file.name), sha256(paths.raw_file)
    warehouse.load_frame(con, frame, source, digest)
    return con


def modelling_frame(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    clean = con.execute("SELECT * FROM clean_accounts ORDER BY account_id").df()
    feats = con.execute("SELECT * FROM account_features ORDER BY account_id").df()
    keep = ["account_id", "default_next_month", "fingerprint", *[c for c in SEGMENT_COLUMNS if c not in feats]]
    frame = feats.merge(clean[keep], on="account_id", validate="one_to_one")
    return frame, clean


def one_se_choice(valid_boot: dict[str, np.ndarray], valid_auc: dict[str, float]) -> tuple[str, float]:
    best = max(valid_auc, key=valid_auc.get)
    se = float(np.std(valid_boot[best], ddof=1))
    for name in ONE_SE_ORDER:
        if name in valid_auc and valid_auc[name] >= valid_auc[best] - se:
            return name, se
    return best, se


def grouped_permutation(model, cal, X: pd.DataFrame, y: np.ndarray, repeats: int = 5) -> dict[str, float]:
    rng = np.random.default_rng(SEED)
    base = roc_auc_score(y, cal.transform(models.predict(model, X)))
    out = {}
    for group, cols in service.REASON_GROUPS.items():
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            perm = rng.permutation(len(X))
            for c in cols:
                shuffled[c] = X[c].to_numpy()[perm]
            drops.append(base - roc_auc_score(y, cal.transform(models.predict(model, shuffled))))
        out[group] = round(float(np.mean(drops)), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def run(paths: Paths | None = None, frame: pd.DataFrame | None = None, reps: int = BOOTSTRAP) -> dict:
    paths = paths or Paths()
    for d in (paths.artifacts, paths.assets, paths.reports):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    econ = Economics()
    out: dict = {"version": VERSION}

    # 1. load, profile, contract
    con = load(paths, frame)
    prof = profile.profile(con)
    stg = con.execute("SELECT * FROM stg_accounts ORDER BY account_id").df()
    load_check = contract.check(stg, "full_load")
    out["data_quality"] = {k: v for k, v in prof.items() if k not in ("nulls", "ranges")}
    out["contract"] = {
        "ok": load_check.ok,
        "blocking_failures": load_check.blocking_failures,
        "warnings": load_check.warnings,
        "rules": len(load_check.steps),
        "warn_rules": {s["step"]: s["n_failed"] for s in load_check.steps if s["severity"] == "warn"},
    }
    (paths.reports / "data_quality.md").write_text(profile.markdown(prof))
    (paths.reports / "contract.html").write_text(contract.html_report(load_check))
    if not load_check.ok:
        raise RuntimeError(f"load failed the data contract: {load_check.summary()['steps']}")
    log.info("loaded %s rows, contract ok", prof["rows"])

    # 2. features and splits
    data, _ = modelling_frame(con)
    data["split"] = splits.assign(data, SplitConfig()).to_numpy()
    con.register("split_rows", data[["account_id", "split"]])
    con.execute("CREATE OR REPLACE TABLE split_assignment AS SELECT * FROM split_rows")
    con.unregister("split_rows")
    parts = {s: data[data["split"] == s].reset_index(drop=True) for s in ("train", "valid", "test")}
    y = {s: parts[s]["default_next_month"].to_numpy() for s in parts}
    out["splits"] = {s: {"rows": int(len(parts[s])), "default_rate": round(float(y[s].mean()), 4)} for s in parts} | {
        "duplicate_groups_crossing": splits.crossing_groups(data, data["split"]),
        "duplicate_groups_crossing_naive_split": splits.naive_crossing(data, SEED),
        "protected_fields_excluded": list(PROTECTED),
    }
    assert not set(PROTECTED) & set(models.FEATURES)

    # 3. candidates
    fitted, raw = {}, {}
    for name in models.CANDIDATES:
        fitted[name] = models.fit(name, parts["train"], y["train"])
        raw[name] = {s: models.predict(fitted[name], parts[s]) for s in ("valid", "test")}
    balanced = clone(models.logistic("balanced")).fit(parts["train"][models.FEATURES], y["train"])
    raw_bal = {s: models.predict(balanced, parts[s]) for s in ("valid", "test")}
    # label-shuffle sanity check: with the labels permuted the pipeline must find nothing. One permutation is noisy
    # (a heavily regularised fit lands on whichever correlated direction the noise picks), so ten are averaged.
    shuffled_auc = []
    for k in range(10):
        perm = np.random.default_rng(SEED + k).permutation(y["train"])
        m = clone(models.logistic()).fit(parts["train"][models.FEATURES], perm)
        shuffled_auc.append(roc_auc_score(y["test"], models.predict(m, parts["test"])))
    out["sanity_shuffled_label_test_auc"] = {
        "mean": round(float(np.mean(shuffled_auc)), 4),
        "min": round(float(np.min(shuffled_auc)), 4),
        "max": round(float(np.max(shuffled_auc)), 4),
        "runs": len(shuffled_auc),
    }

    vb_idx = metrics.bootstrap_indices(len(y["valid"]), reps, SEED, strata=y["valid"])
    valid_boot = metrics.bootstrap_auc(y["valid"], {n: raw[n]["valid"] for n in raw}, vb_idx)
    valid_auc = {n: float(roc_auc_score(y["valid"], raw[n]["valid"])) for n in raw}
    champion, se = one_se_choice(valid_boot, valid_auc)
    best = max(valid_auc, key=valid_auc.get)
    out["selection"] = {
        "rule": "simplest model within one bootstrap SE of the best validation ROC-AUC",
        "order_simplest_first": list(ONE_SE_ORDER),
        "valid_auc": {n: round(v, 4) for n, v in valid_auc.items()},
        "valid_auc_ci": {n: metrics.interval(v) for n, v in valid_boot.items()},
        "best": best,
        "se_best": round(se, 4),
        "champion": champion,
        "paired_diff_vs_champion": {
            n: metrics.interval(valid_boot[n] - valid_boot[champion]) for n in raw if n != champion
        },
    }
    log.info("champion %s", champion)

    # 4. calibration on out-of-fold training scores
    oof = calibration.out_of_fold(champion, parts["train"], y["train"], parts["train"]["fingerprint"].to_numpy())
    cal_table, calibrators = {}, {}
    for method in calibration.METHODS:
        cal = calibration.Calibrator(method).fit(oof, y["train"])
        calibrators[method] = cal
        pv = cal.transform(raw[champion]["valid"])
        cal_table[method] = {
            k: metrics.summary(y["valid"], pv)[k] for k in ("ece", "brier", "log_loss", "roc_auc", "mean_pd")
        }
    cal_choice = min(cal_table, key=lambda m: (cal_table[m]["brier"], cal_table[m]["ece"]))
    cal = calibrators[cal_choice]
    out["calibration"] = {"choice": cal_choice, "fit_on": "out-of-fold training scores", "valid": cal_table}
    p = {s: cal.transform(raw[champion][s]) for s in ("valid", "test")}
    va = cal if cal_choice == "venn_abers" else calibrators["venn_abers"]
    width = np.diff(va.interval(raw[champion]["test"]), axis=1).ravel()
    out["calibration"]["venn_abers_interval_width_test"] = {
        "median": round(float(np.median(width)), 4),
        "p95": round(float(np.quantile(width, 0.95)), 4),
    }

    # 5. thresholds priced on validation
    lv, mv = costs.account_costs(parts["valid"], econ)
    lt, mt = costs.account_costs(parts["test"], econ)
    threshold = costs.choose_threshold(y["valid"], p["valid"], lv, mv)
    ev_k = costs.choose_ev_k(y["valid"], p["valid"], lv, mv)
    valid_costs = {
        "threshold": costs.policy_cost(y["valid"], p["valid"] >= threshold, lv, mv)["total_cost"],
        "expected_value": costs.policy_cost(y["valid"], costs.expected_value_decline(p["valid"], lv, mv, ev_k), lv, mv)[
            "total_cost"
        ],
    }
    policy = min(valid_costs, key=valid_costs.get)
    rule_threshold = costs.choose_threshold(y["valid"], raw["delay_rule"]["valid"], lv, mv)
    # the same account-level economics on the simpler models, so the model and the pricing get separate credit
    base_k = {n: costs.choose_ev_k(y["valid"], raw[n]["valid"], lv, mv) for n in ("delay_rule", "logistic")}
    curve = costs.threshold_curve(y["valid"], p["valid"], lv, mv)

    decisions = {
        "approve_all": np.zeros(len(y["test"]), bool),
        "delay_rule": raw["delay_rule"]["test"] >= rule_threshold,
        "champion_at_0.5": p["test"] >= 0.5,
        "champion_threshold": p["test"] >= threshold,
        "delay_rule_expected_value": costs.expected_value_decline(
            raw["delay_rule"]["test"], lt, mt, base_k["delay_rule"]
        ),
        "logistic_expected_value": costs.expected_value_decline(raw["logistic"]["test"], lt, mt, base_k["logistic"]),
        "champion_expected_value": costs.expected_value_decline(p["test"], lt, mt, ev_k),
    }
    chosen_key = "champion_threshold" if policy == "threshold" else "champion_expected_value"
    test_costs = {
        k: costs.policy_cost(y["test"], d, lt, mt) | metrics.at_threshold(y["test"], d) for k, d in decisions.items()
    }
    tb_idx = metrics.bootstrap_indices(len(y["test"]), reps, SEED + 1)

    def boot_saving(a: str, b: str) -> list[float]:
        da, db = decisions[a], decisions[b]
        vals = []
        for i in tb_idx:
            ca = costs.policy_cost(y["test"][i], da[i], lt[i], mt[i])["total_cost"]
            cb = costs.policy_cost(y["test"][i], db[i], lt[i], mt[i])["total_cost"]
            vals.append(ca - cb)
        return metrics.interval(np.array(vals))

    saving_all = test_costs["approve_all"]["total_cost"] - test_costs[chosen_key]["total_cost"]
    saving_rule = test_costs["delay_rule"]["total_cost"] - test_costs[chosen_key]["total_cost"]
    saving_rule_ev = test_costs["delay_rule_expected_value"]["total_cost"] - test_costs[chosen_key]["total_cost"]
    out["decision"] = {
        "economics": {k: v for k, v in econ.__dict__.items() if k != "notes"},
        "economics_notes": list(econ.notes),
        "threshold": threshold,
        "ev_k": ev_k,
        "rule_threshold": rule_threshold,
        "valid_cost": valid_costs,
        "policy": policy,
        "test": test_costs,
        "saving_vs_approve_all": saving_all,
        "saving_vs_approve_all_ci": boot_saving("approve_all", chosen_key),
        "saving_vs_delay_rule": saving_rule,
        "saving_vs_delay_rule_ci": boot_saving("delay_rule", chosen_key),
        "saving_vs_delay_rule_expected_value": saving_rule_ev,
        "saving_vs_delay_rule_expected_value_ci": boot_saving("delay_rule_expected_value", chosen_key),
        "saving_vs_logistic_expected_value_ci": boot_saving("logistic_expected_value", chosen_key),
        "baseline_ev_k": base_k,
        "saving_vs_approve_all_usd": round(saving_all / econ.twd_per_usd),
        "saving_per_1000_accounts_usd": round(saving_all / econ.twd_per_usd / len(y["test"]) * 1000),
        "loss_reduction_vs_approve_all": round(saving_all / test_costs["approve_all"]["total_cost"], 4),
    }

    # 6. test scorecard: champion calibrated, the rest as fitted, plus the balanced-weight variant
    tests = {n: metrics.summary(y["test"], raw[n]["test"]) for n in raw}
    tests[f"{champion}_calibrated"] = metrics.summary(y["test"], p["test"])
    tests["logistic_balanced_weights"] = metrics.summary(y["test"], raw_bal["test"])
    te_idx = metrics.bootstrap_indices(len(y["test"]), reps, SEED + 2, strata=y["test"])
    test_boot = metrics.bootstrap_auc(y["test"], {n: raw[n]["test"] for n in raw}, te_idx)
    for n in raw:
        tests[n]["roc_auc_ci"] = metrics.interval(test_boot[n])
    out["test"] = tests
    out["test_paired_auc_diff_vs_champion"] = {
        n: metrics.interval(test_boot[n] - test_boot[champion]) for n in raw if n != champion
    }
    out["importance_auc_drop"] = grouped_permutation(fitted[champion], cal, parts["test"], y["test"])
    out["logistic_weights"] = {k: round(float(v), 4) for k, v in models.logistic_weights(fitted["logistic"]).items()}

    # 7. segments
    chosen_decline = decisions[chosen_key]
    seg = segments.table(parts["test"], y["test"], p["test"], chosen_decline)
    out["segments"] = seg.to_dict("records")
    out["segment_flags"] = [
        f"{r['segment']}={r['value']}: {r['flag']}" for r in out["segments"] if r["flag"] not in ("", "too small")
    ]
    (paths.reports / "segments.md").write_text(segments.markdown(seg, tests[f"{champion}_calibrated"]["roc_auc"]))

    # 8. bundle, reasons, monitoring
    reference = parts["train"][models.NUMERIC].median().to_dict()
    reference["education_group"] = parts["train"]["education_group"].mode().iloc[0]
    bundle = service.ScoringBundle(
        version=VERSION,
        model_name=champion,
        model=fitted[champion],
        calibrator=cal,
        policy=policy,
        threshold=threshold,
        ev_k=ev_k,
        reference=reference,
        economics=econ,
    )
    bundle.save(paths)
    reasons = bundle.reasons(parts["test"], p["test"])
    declined_reasons = [r[0]["reason"] for r, d in zip(reasons, chosen_decline, strict=True) if d and r]
    out["reasons"] = {
        "declined_with_a_reason": round(len(declined_reasons) / max(int(chosen_decline.sum()), 1), 4),
        "top_reason_counts": pd.Series(declined_reasons).value_counts().to_dict(),
    }

    test_ids = parts["test"]["account_id"]
    test_stg = stg[stg["account_id"].isin(test_ids)].reset_index(drop=True)
    batches = monitor.make_batches(test_stg)
    mon = monitor.run(bundle, batches, parts["valid"], con)
    out["monitoring"] = mon.to_dict("records")
    (paths.reports / "monitoring.md").write_text(monitor.markdown(mon, float(p["valid"].mean())))

    # 9. charts and metrics
    charts.render(paths.assets, prof, y, raw, p, champion, calibrators, curve, threshold, seg, mon, out)
    out["runtime_seconds"] = round(time.perf_counter() - t0, 1)
    _write_json(paths.artifacts / "metrics.json", out)
    con.close()
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(_clean(data), indent=2))
