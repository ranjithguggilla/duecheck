"""How the champion holds up inside segments: ranking, calibration and decisions per group, with flags."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import metrics
from .config import SEGMENT_COLUMNS

AUC_GAP_FLAG = 0.05  # segment AUC more than this below overall, with the interval below overall too
CALIBRATION_RATIO_BAND = (0.8, 1.25)  # mean predicted PD / observed default rate
MIN_SEGMENT = 200


def table(
    frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, decline: np.ndarray, reps: int = 300, seed: int = 7
) -> pd.DataFrame:
    y, p, decline = np.asarray(y), np.asarray(p), np.asarray(decline).astype(bool)
    overall = roc_auc_score(y, p)
    rows = []
    for col in SEGMENT_COLUMNS:
        for value, idx in frame.groupby(col, sort=True).indices.items():
            ys, ps, ds = y[idx], p[idx], decline[idx]
            row = {"segment": col, "value": str(value), "n": int(len(idx)), "default_rate": round(ys.mean(), 4)}
            row["mean_pd"] = round(float(ps.mean()), 4)
            row["calibration_ratio"] = round(float(ps.mean() / ys.mean()), 3) if ys.sum() else None
            conf = metrics.at_threshold(ys, ds)
            row.update({k: conf[k] for k in ("decline_rate", "recall", "false_positive_rate")})
            if len(idx) >= MIN_SEGMENT and 0 < ys.sum() < len(ys):
                boot = metrics.bootstrap_indices(len(idx), reps, seed, strata=ys)
                aucs = np.array([roc_auc_score(ys[b], ps[b]) for b in boot])
                row["roc_auc"] = round(float(roc_auc_score(ys, ps)), 4)
                row["auc_ci"] = metrics.interval(aucs)
                row["ece"] = round(metrics.ece(ys, ps), 4)
                low_auc = (overall - row["roc_auc"] > AUC_GAP_FLAG) and row["auc_ci"][1] < overall
                lo, hi = CALIBRATION_RATIO_BAND
                miscal = not (lo <= row["calibration_ratio"] <= hi)
                row["flag"] = ", ".join(f for f, on in (("ranking", low_auc), ("calibration", miscal)) if on)
            else:
                row.update({"roc_auc": None, "auc_ci": None, "ece": None, "flag": "too small"})
            rows.append(row)
    return pd.DataFrame(rows)


def markdown(t: pd.DataFrame, overall_auc: float) -> str:
    lines = [
        "# Segment stability (test split)",
        "",
        f"Overall test ROC-AUC {overall_auc:.4f}. Flags: ranking = AUC more than {AUC_GAP_FLAG} below overall with "
        f"the 95% interval also below; calibration = mean PD / observed rate outside {CALIBRATION_RATIO_BAND}.",
        "",
        "| segment | value | n | default rate | mean PD | ratio | ROC-AUC [95% CI] | ECE | decline rate | recall "
        "| FPR | flag |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in t.itertuples():
        auc = "n/a" if pd.isna(r.roc_auc) else f"{r.roc_auc:.3f} [{r.auc_ci[0]:.3f}, {r.auc_ci[1]:.3f}]"
        e = "n/a" if pd.isna(r.ece) else f"{r.ece:.3f}"
        ratio = "n/a" if pd.isna(r.calibration_ratio) else f"{r.calibration_ratio:.2f}"
        lines.append(
            f"| {r.segment} | {r.value} | {r.n:,} | {r.default_rate:.3f} | {r.mean_pd:.3f} | {ratio} "
            f"| {auc} | {e} | {r.decline_rate:.3f} | {r.recall:.3f} | {r.false_positive_rate:.3f} | {r.flag or '-'} |"
        )
    return "\n".join(lines) + "\n"
