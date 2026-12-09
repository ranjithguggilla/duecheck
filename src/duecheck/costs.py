"""Price each decision and pick the decline threshold that minimises total cost on the validation split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Economics

GRID = np.round(np.arange(0.02, 0.951, 0.01), 2)


def account_costs(frame: pd.DataFrame, econ: Economics | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per account, in NT$: (avoidable loss if approved and it defaults, cost if frozen and it stays good)."""
    econ = econ or Economics()
    balance = frame["balance"].to_numpy(float)
    unused = np.maximum(frame["limit_bal"].to_numpy(float) - balance, 0.0)
    loss = econ.roll_rate * econ.lgd * econ.ccf * unused
    keep = econ.margin_rate * frame["avg_balance"].to_numpy(float) * (1 + econ.attrition * econ.lifetime_years)
    margin = econ.relationship_value + keep
    return loss, margin


def policy_cost(y: np.ndarray, decline: np.ndarray, loss: np.ndarray, margin: np.ndarray) -> dict:
    y, d = np.asarray(y).astype(bool), np.asarray(decline).astype(bool)
    false_approval = float(loss[~d & y].sum())
    false_decline = float(margin[d & ~y].sum())
    return {
        "false_approval_cost": round(false_approval),
        "false_decline_cost": round(false_decline),
        "total_cost": round(false_approval + false_decline),
        "accounts": int(len(y)),
    }


def threshold_curve(y, p, loss, margin) -> pd.DataFrame:
    rows = []
    for t in GRID:
        c = policy_cost(y, p >= t, loss, margin)
        rows.append({"threshold": float(t), **c})
    return pd.DataFrame(rows)


def choose_threshold(y, p, loss, margin) -> float:
    """Lowest-cost cutoff; ties go to the higher cutoff (fewer declines)."""
    curve = threshold_curve(y, p, loss, margin)
    best = curve["total_cost"].min()
    return float(curve.loc[curve["total_cost"] == best, "threshold"].max())


def expected_value_decline(p: np.ndarray, loss: np.ndarray, margin: np.ndarray, k: float = 1.0) -> np.ndarray:
    """Account-level rule: decline when expected loss beats expected margin, p * loss > k * (1 - p) * margin."""
    return p * loss > k * (1 - p) * margin


def choose_ev_k(y, p, loss, margin) -> float:
    """Scale k on validation so the account-level rule absorbs any remaining miscalibration."""
    ks = np.round(np.exp(np.linspace(np.log(0.25), np.log(4.0), 41)), 4)
    costs = [policy_cost(y, expected_value_decline(p, loss, margin, k), loss, margin)["total_cost"] for k in ks]
    return float(ks[int(np.argmin(costs))])
