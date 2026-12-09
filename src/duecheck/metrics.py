"""Scoring metrics, calibration error, PSI and paired bootstrap intervals. Every reported number comes from here."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error over equal-count bins: sum_b (n_b / n) * |mean(y_b) - mean(p_b)|."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p, kind="mergesort")
    total = 0.0
    for idx in np.array_split(order, bins):
        if len(idx):
            total += len(idx) * abs(y[idx].mean() - p[idx].mean())
    return float(total / len(y))


def ks(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summary(y: np.ndarray, p: np.ndarray) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {
        "n": int(len(y)),
        "default_rate": round(float(y.mean()), 4),
        "mean_pd": round(float(p.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "ks": round(ks(y, p), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "log_loss": round(float(log_loss(y, p)), 4),
        "ece": round(ece(y, p), 4),
    }


def at_threshold(y: np.ndarray, decline: np.ndarray) -> dict:
    """Confusion counts for a decline decision (positive class = default, flagged = declined)."""
    y, d = np.asarray(y).astype(bool), np.asarray(decline).astype(bool)
    tp, fp = int((d & y).sum()), int((d & ~y).sum())
    fn, tn = int((~d & y).sum()), int((~d & ~y).sum())
    return {
        "declined": int(d.sum()),
        "decline_rate": round(float(d.mean()), 4),
        "recall": round(tp / max(tp + fn, 1), 4),
        "precision": round(tp / max(tp + fp, 1), 4),
        "false_positive_rate": round(fp / max(fp + tn, 1), 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def bootstrap_indices(n: int, reps: int, seed: int, strata: np.ndarray | None = None) -> np.ndarray:
    """Row indices for `reps` bootstrap resamples, stratified on `strata` so every resample has both classes."""
    rng = np.random.default_rng(seed)
    if strata is None:
        return rng.integers(0, n, size=(reps, n))
    out = np.empty((reps, n), dtype=np.int64)
    pos = 0
    for value in np.unique(strata):
        members = np.flatnonzero(strata == value)
        out[:, pos : pos + len(members)] = rng.choice(members, size=(reps, len(members)), replace=True)
        pos += len(members)
    return out


def interval(values: np.ndarray, level: float = 0.95) -> list[float]:
    lo, hi = np.quantile(values, [(1 - level) / 2, 1 - (1 - level) / 2])
    return [round(float(lo), 4), round(float(hi), 4)]


def bootstrap_auc(y: np.ndarray, scores: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    """AUC of every model on the same resamples, so differences between models are paired."""
    y = np.asarray(y)
    return {name: np.array([roc_auc_score(y[i], s[i]) for i in idx]) for name, s in scores.items()}


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index with decile edges taken from the reference sample."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # near-constant feature: compare category shares instead
        values = np.union1d(np.unique(reference), np.unique(current))
        r = np.array([(reference == v).mean() for v in values])
        c = np.array([(current == v).mean() for v in values])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(reference, edges)[0] / len(reference)
        c = np.histogram(current, edges)[0] / len(current)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))
