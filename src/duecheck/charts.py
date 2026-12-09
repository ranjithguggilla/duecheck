"""README and report charts (matplotlib, Agg backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from .monitor import PSI_ALERT, PSI_WARN  # noqa: E402

COLORS = {"delay_rule": "#8c8c8c", "logistic": "#1f77b4", "tree": "#2ca02c", "boosted": "#d62728"}
STATUS = {"ok": "#2ca02c", "warn": "#ff9f1c", "alert": "#d62728", "blocked": "#555555"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def data_quality(prof: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    labels = ["defaults", "education 0/5/6", "marriage 0", "bill > limit (Sep)", "paid-flag + unpaid bill"]
    vals = [
        prof["positives"],
        prof["undocumented_education"],
        prof["undocumented_marriage"],
        prof["bill_over_limit_sep"],
        prof["paid_flag_with_unpaid_balance_sep"],
    ]
    ax.barh(labels[::-1], vals[::-1], color=["#ff9f1c"] * 4 + ["#1f77b4"])
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f" {v:,}", va="center")
    ax.set_title(f"What the profile found in {prof['rows']:,} accounts")
    ax.set_xlim(0, max(vals) * 1.25)

    ax = axes[1]
    months = list(prof["pay_status"].keys())
    codes = list(range(-2, 9))
    grid = np.array([[prof["pay_status"][m].get(c, 0) for c in codes] for m in months], float)
    share = grid / grid.sum(axis=1, keepdims=True)
    im = ax.imshow(share, cmap="Blues", aspect="auto", vmax=0.6)
    ax.set_xticks(range(len(codes)), codes)
    ax.set_yticks(range(len(months)), [m.replace("pay_", "") for m in months])
    for i in range(len(months)):
        for j in range(len(codes)):
            if grid[i, j]:
                ax.text(j, i, f"{int(grid[i, j])}", ha="center", va="center", fontsize=6.5)
    ax.set_xlabel("repayment status code (-2 no use, -1 paid in full, 0 revolving, k = k months late)")
    ax.set_title("Status code 1 almost vanishes after September")
    fig.colorbar(im, ax=ax, fraction=0.03, label="share of month")
    _save(fig, path)


def roc_pr(y, raw, p, champion, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, scores in raw.items():
        s = p["test"] if name == champion else scores["test"]
        fpr, tpr, _ = roc_curve(y["test"], s)
        prec, rec, _ = precision_recall_curve(y["test"], s)
        lw = 2.4 if name == champion else 1.3
        label = f"{name} (champion)" if name == champion else name
        axes[0].plot(fpr, tpr, color=COLORS[name], lw=lw, label=label)
        axes[1].plot(rec, prec, color=COLORS[name], lw=lw, label=label)
    axes[0].plot([0, 1], [0, 1], ":", color="#999")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="ROC, test split")
    axes[1].axhline(y["test"].mean(), ls=":", color="#999")
    axes[1].set(xlabel="recall", ylabel="precision", title="Precision-recall, test split")
    axes[0].legend(loc="lower right")
    _save(fig, path)


def reliability(y, raw, champion, calibrators, choice, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for method, style in (("none", ("#999", "o--")), (choice, ("#1f77b4", "s-"))):
        pt = calibrators[method].transform(raw[champion]["test"])
        order = np.argsort(pt)
        bins = np.array_split(order, 10)
        xs = [pt[b].mean() for b in bins]
        ys = [y["test"][b].mean() for b in bins]
        label = "uncalibrated" if method == "none" else f"{method} (chosen)"
        ax.plot(xs, ys, style[1], color=style[0], label=label)
    ax.plot([0, 0.8], [0, 0.8], ":", color="#666")
    ax.set(
        xlabel="mean predicted PD (decile)", ylabel="observed default rate", title=f"Calibration of {champion}, test"
    )
    ax.legend()
    _save(fig, path)


def cost_curve(curve: pd.DataFrame, threshold: float, out: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    twd = 1e6
    ax.plot(curve["threshold"], curve["total_cost"] / twd, color="#1f77b4", label="total")
    ax.plot(curve["threshold"], curve["false_approval_cost"] / twd, color="#d62728", lw=1, label="false approvals")
    ax.plot(curve["threshold"], curve["false_decline_cost"] / twd, color="#2ca02c", lw=1, label="false declines")
    ax.axvline(threshold, color="#333", ls="--", lw=1)
    ax.text(threshold, ax.get_ylim()[1] * 0.92, f" cutoff {threshold:.2f}")
    ax.set(xlabel="decline if PD >=", ylabel="cost, NT$ million", title="Validation cost by cutoff")
    ax.legend()
    ax = axes[1]
    test = out["decision"]["test"]
    names = list(test)
    labels = [
        n.replace("_expected_value", " + account EV").replace("champion_", "champion ").replace("_", " ") for n in names
    ]
    vals = [test[n]["total_cost"] / twd for n in names]
    colors = ["#08519c" if n.startswith("champion") else "#9e9e9e" for n in names]
    ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f" {v:,.1f}", va="center")
    ax.set(xlabel="test cost, NT$ million", title="Policies on the test split")
    ax.set_xlim(0, max(vals) * 1.2)
    _save(fig, path)


def segment_forest(seg: pd.DataFrame, overall: float, path: Path) -> None:
    s = seg.dropna(subset=["roc_auc"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(s) + 1.2))
    ypos = np.arange(len(s))[::-1]
    for yy, r in zip(ypos, s.itertuples(), strict=True):
        color = "#d62728" if r.flag else "#1f77b4"
        ax.plot(r.auc_ci, [yy, yy], color=color, lw=2)
        ax.plot(r.roc_auc, yy, "o", color=color)
    ax.axvline(overall, color="#333", ls="--", lw=1)
    ax.set_yticks(ypos, [f"{r.segment}: {r.value} (n={r.n:,})" for r in s.itertuples()])
    ax.set(xlabel="ROC-AUC with 95% bootstrap interval", title="Ranking quality by segment, test split")
    _save(fig, path)


def monitoring(mon: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(mon))
    score = mon["score_psi"].fillna(0).to_numpy()
    feat = mon["max_feature_psi"].fillna(0).to_numpy()
    ax.bar(x - 0.2, score, 0.4, color=[STATUS[s] for s in mon["status"]], label="score PSI")
    ax.bar(x + 0.2, feat, 0.4, color=[STATUS[s] for s in mon["status"]], alpha=0.45, label="max feature PSI")
    for xi, s in zip(x, mon["status"], strict=True):
        if s == "blocked":
            ax.text(xi, 0.01, "blocked\nby contract", ha="center", fontsize=7)
    ax.axhline(PSI_WARN, color="#ff9f1c", ls="--", lw=1)
    ax.axhline(PSI_ALERT, color="#d62728", ls="--", lw=1)
    ax.set_xticks(x, mon["batch"], rotation=20, ha="right")
    ax.set(ylabel="PSI vs validation", title="Batch monitoring replay (colour = status)")
    ax.legend()
    _save(fig, path)


def importance(imp: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    names = list(imp)[::-1]
    ax.barh(names, [imp[n] for n in names], color="#1f77b4")
    ax.set(xlabel="test ROC-AUC lost when the group is shuffled", title="Which evidence the model leans on")
    _save(fig, path)


def render(assets: Path, prof, y, raw, p, champion, calibrators, curve, threshold, seg, mon, out) -> None:
    assets.mkdir(parents=True, exist_ok=True)
    data_quality(prof, assets / "data_quality.png")
    roc_pr(y, raw, p, champion, assets / "roc_pr.png")
    reliability(y, raw, champion, calibrators, out["calibration"]["choice"], assets / "calibration.png")
    cost_curve(curve, threshold, out, assets / "cost_curve.png")
    segment_forest(seg, out["test"][f"{champion}_calibrated"]["roc_auc"], assets / "segments.png")
    monitoring(mon, assets / "monitoring.png")
    importance(out["importance_auc_drop"], assets / "importance.png")
