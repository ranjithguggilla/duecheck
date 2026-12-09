"""Scoring: contract check, the training feature SQL, calibrated PD, decision and plain-language reasons."""

from __future__ import annotations

from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd

from . import contract, models, warehouse
from .calibration import Calibrator
from .config import Economics, Paths

STG_TO_RAW = {
    "account_id": "ID",
    "limit_bal": "LIMIT_BAL",
    "sex_code": "SEX",
    "education_code": "EDUCATION",
    "marriage_code": "MARRIAGE",
    "age": "AGE",
    "pay_sep": "PAY_0",
    "pay_aug": "PAY_2",
    "pay_jul": "PAY_3",
    "pay_jun": "PAY_4",
    "pay_may": "PAY_5",
    "pay_apr": "PAY_6",
    **{f"bill_{m}": f"BILL_AMT{i}" for i, m in enumerate(["sep", "aug", "jul", "jun", "may", "apr"], 1)},
    **{f"paid_{m}": f"PAY_AMT{i}" for i, m in enumerate(["sep", "aug", "jul", "jun", "may", "apr"], 1)},
    "default_next_month": "default payment next month",
}

# Reason groups: features that move together are reset together, so a reason is one idea, not one column
REASON_GROUPS = {
    "september_delay": ["delay_sep"],
    "late_history": ["delay_aug", "delay_jul", "delay_jun", "delay_may", "delay_apr", "months_delayed", "max_delay"],
    "utilisation": ["util_sep", "util_avg", "util_max", "util_trend"],
    "repayment": ["pay_ratio_sep", "pay_ratio_avg", "paid_to_limit"],
    "limit": ["log_limit"],
    "card_activity": ["months_no_use", "months_paid_full"],
    "age": ["age"],
    "education": ["education_group"],
}


def describe(group: str, row: pd.Series) -> str:
    texts = {
        "september_delay": f"September payment is {int(row['delay_sep'])} month(s) behind",
        "late_history": f"Paid late in {int(row['months_delayed'])} of the last 6 months "
        f"(worst delay {int(row['max_delay'])} month(s))",
        "utilisation": f"Using {row['util_sep']:.0%} of the credit limit (6-month average {row['util_avg']:.0%})",
        "repayment": f"Repaid {row['pay_ratio_avg']:.0%} of each previous bill on average",
        "limit": f"Credit limit of NT${np.exp(row['log_limit']):,.0f} is lower than typical",
        "card_activity": f"Card fully paid or unused in only {int(row['months_paid_full'] + row['months_no_use'])} "
        "of 6 months",
        "age": f"Age {int(row['age'])} sits in a higher-default age range in the training data",
        "education": f"Education group '{row['education_group']}' has a higher default rate in the training data",
    }
    return texts[group]


@dataclass
class ScoringBundle:
    version: str
    model_name: str
    model: object
    calibrator: Calibrator
    policy: str  # "threshold" or "expected_value"
    threshold: float
    ev_k: float
    reference: dict
    economics: Economics = field(default_factory=Economics)

    def probabilities(self, features: pd.DataFrame) -> np.ndarray:
        return self.calibrator.transform(models.predict(self.model, features))

    def decide(self, features: pd.DataFrame, p: np.ndarray) -> np.ndarray:
        if self.policy == "threshold":
            return p >= self.threshold
        from .costs import account_costs, expected_value_decline

        loss, margin = account_costs(features, self.economics)
        return expected_value_decline(p, loss, margin, self.ev_k)

    def reasons(self, features: pd.DataFrame, p: np.ndarray, top: int = 4) -> list[list[dict]]:
        """Reset each reason group to the training reference and record how much the PD falls."""
        out: list[list[dict]] = [[] for _ in range(len(features))]
        for group, cols in REASON_GROUPS.items():
            changed = features.copy()
            for c in cols:
                changed[c] = self.reference[c]
            delta = p - self.probabilities(changed)
            for i, d in enumerate(delta):
                if d > 0.005:
                    out[i].append({"reason": group, "impact": round(float(d), 4)})
        for i, row in enumerate(out):
            row.sort(key=lambda r: -r["impact"])
            del row[top:]
            for r in row:
                r["text"] = describe(r["reason"], features.iloc[i])
        return out

    def save(self, paths: Paths | None = None) -> None:
        paths = paths or Paths()
        paths.artifacts.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, paths.artifacts / "scoring_bundle.joblib")


def load(paths: Paths | None = None) -> ScoringBundle:
    paths = paths or Paths()
    return joblib.load(paths.artifacts / "scoring_bundle.joblib")


def to_raw(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "default_next_month" not in frame.columns:
        frame["default_next_month"] = pd.NA
    return frame.rename(columns=STG_TO_RAW)


def score_frame(bundle: ScoringBundle, accounts: pd.DataFrame, with_reasons: bool = True) -> dict:
    """Score accounts given in staging names (limit_bal, pay_sep, ...). Blocks the batch if the contract fails."""
    accounts = accounts.copy()
    for c in contract.INPUT_COLUMNS:
        if c in accounts.columns:
            accounts[c] = pd.to_numeric(accounts[c], errors="coerce")
    result = contract.check(accounts, "scoring_request", require_label=False)
    if not result.ok:
        failed = [s for s in result.steps if s["severity"] == "block" and not s["passed"]]
        return {"ok": False, "error": "contract failed", "failed_steps": failed}
    feats = warehouse.features_for(to_raw(accounts))
    feats = feats.set_index("account_id").loc[accounts["account_id"].to_numpy()].reset_index()
    p = bundle.probabilities(feats)
    decline = bundle.decide(feats, p)
    interval = bundle.calibrator.interval(models.predict(bundle.model, feats))
    reasons = bundle.reasons(feats, p) if with_reasons else [[] for _ in p]
    rows = []
    for i in range(len(feats)):
        rows.append(
            {
                "account_id": int(feats["account_id"].iloc[i]),
                "pd": round(float(p[i]), 4),
                "pd_interval": None if interval is None else [round(float(v), 4) for v in interval[i]],
                "decision": "decline" if decline[i] else "approve",
                "unused_limit": round(float(max(feats["limit_bal"].iloc[i] - feats["balance"].iloc[i], 0.0))),
                "reasons": reasons[i],
            }
        )
    return {
        "ok": True,
        "model": bundle.model_name,
        "version": bundle.version,
        "policy": bundle.policy,
        "warnings": [s["step"] for s in result.steps if s["severity"] == "warn" and s["n_failed"] > 0],
        "accounts": rows,
    }


def score_one(bundle: ScoringBundle, payload: dict) -> dict:
    """One account as a flat dict of staging fields. Missing fields fail the contract rather than being guessed."""
    frame = pd.DataFrame([{**{"account_id": 0}, **payload}])
    out = score_frame(bundle, frame)
    if not out["ok"]:
        return out
    return {k: v for k, v in out.items() if k != "accounts"} | out["accounts"][0]
