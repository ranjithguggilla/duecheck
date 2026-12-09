"""Batch monitoring: every scoring batch is contract-checked, scored and compared with the validation reference.

The batches are replayed from the test split: six clean ones, one with a shifted population (younger accounts with
small limits), one with more undocumented codes than the contract tolerates, and one with corrupted fields.
"""

from __future__ import annotations

import datetime as dt

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import contract, metrics, service, warehouse

PSI_WARN = 0.10
PSI_ALERT = 0.25
WATCHED = ["log_limit", "age", "delay_sep", "months_delayed", "util_sep", "pay_ratio_avg"]


def make_batches(test_stg: pd.DataFrame, seed: int = 11, size: int = 1000) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    size = min(size, len(test_stg) // 6)
    order = rng.permutation(len(test_stg))
    batches = {f"clean_{k + 1}": test_stg.iloc[idx] for k, idx in enumerate(np.array_split(order[: 6 * size], 6))}

    w = np.where(test_stg["limit_bal"] <= 50000, 6.0, 1.0) * np.where(test_stg["age"] < 30, 3.0, 1.0)
    pick = rng.choice(len(test_stg), size=size, replace=False, p=w / w.sum())
    batches["shifted_population"] = test_stg.iloc[pick]

    w = np.where(~test_stg["education_code"].isin(contract.DOCUMENTED_EDUCATION), 12.0, 1.0)
    pick = rng.choice(len(test_stg), size=size, replace=False, p=w / w.sum())
    batches["undocumented_codes"] = test_stg.iloc[pick]

    broken = test_stg.iloc[rng.choice(len(test_stg), size=size, replace=False)].copy()
    broken["limit_bal"] = broken["limit_bal"].astype(float)
    broken.iloc[:20, broken.columns.get_loc("limit_bal")] = np.nan
    broken.iloc[20:50, broken.columns.get_loc("education_code")] = 9
    broken.iloc[50:60, broken.columns.get_loc("age")] = -1
    batches["corrupted_fields"] = broken
    return batches


def run(
    bundle: service.ScoringBundle,
    batches: dict[str, pd.DataFrame],
    reference: pd.DataFrame,
    con: duckdb.DuckDBPyConnection | None = None,
) -> pd.DataFrame:
    ref_p = bundle.probabilities(reference)
    rows = []
    for name, batch in batches.items():
        chk = contract.check(batch, name)
        row = {"batch": name, "rows": int(len(batch)), "contract_ok": chk.ok, "contract_warnings": chk.warnings}
        if not chk.ok:
            failed = [s["step"] for s in chk.steps if s["severity"] == "block" and not s["passed"]]
            row.update({"status": "blocked", "detail": "; ".join(sorted(set(failed)))})
            rows.append(row)
            continue
        feats = warehouse.features_for(service.to_raw(batch))
        y = batch.set_index("account_id").loc[feats["account_id"], "default_next_month"].to_numpy()
        p = bundle.probabilities(feats)
        feature_psi = {c: metrics.psi(reference[c].to_numpy(), feats[c].to_numpy()) for c in WATCHED}
        top = max(feature_psi, key=feature_psi.get)
        score_psi = metrics.psi(ref_p, p)
        worst = max(score_psi, feature_psi[top])
        status = "alert" if worst >= PSI_ALERT else "warn" if worst >= PSI_WARN or chk.warnings else "ok"
        detail = []
        if chk.warnings:
            detail.append("undocumented codes above 2%")
        if worst >= PSI_WARN:
            detail.append(f"PSI {top} {feature_psi[top]:.2f}")
        row.update(
            {
                "status": status,
                "detail": "; ".join(detail) or "-",
                "score_psi": round(score_psi, 4),
                "max_feature_psi": round(feature_psi[top], 4),
                "max_feature": top,
                "mean_pd": round(float(p.mean()), 4),
                "observed_default_rate": round(float(y.mean()), 4),
                "roc_auc": round(float(roc_auc_score(y, p)), 4),
                "decline_rate": round(float(bundle.decide(feats, p).mean()), 4),
            }
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    if con is not None:
        out_db = out.assign(checked_at=dt.datetime.now(dt.UTC).replace(tzinfo=None), model_version=bundle.version)
        con.register("monitor_rows", out_db)
        con.execute("CREATE OR REPLACE TABLE monitor_batches AS SELECT * FROM monitor_rows")
        con.unregister("monitor_rows")
    return out


def markdown(t: pd.DataFrame, reference_mean_pd: float) -> str:
    lines = [
        "# Batch monitoring replay",
        "",
        f"Reference: validation split, mean PD {reference_mean_pd:.4f}. Status rules: blocked = contract failure; "
        f"alert = score or feature PSI >= {PSI_ALERT}; warn = PSI >= {PSI_WARN} or contract warnings.",
        "",
        "| batch | rows | status | detail | score PSI | max feature PSI | mean PD | observed default rate | ROC-AUC "
        "| decline rate |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in t.to_dict("records"):
        if r["status"] == "blocked":
            lines.append(f"| {r['batch']} | {r['rows']} | blocked | {r['detail']} | - | - | - | - | - | - |")
        else:
            lines.append(
                f"| {r['batch']} | {r['rows']} | {r['status']} | {r['detail']} | {r['score_psi']:.3f} "
                f"| {r['max_feature_psi']:.3f} ({r['max_feature']}) | {r['mean_pd']:.3f} "
                f"| {r['observed_default_rate']:.3f} | {r['roc_auc']:.3f} | {r['decline_rate']:.3f} |"
            )
    return "\n".join(lines) + "\n"
