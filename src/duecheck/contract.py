"""The data contract, enforced with pointblank on every load and every scoring batch.

Blocking rules stop a batch: a type, key or range a downstream step relies on is broken. Warning rules let the batch
through but are reported: the UCI file itself carries a few undocumented codes, so those are tolerated up to a share.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pointblank as pb

PAY = ["pay_sep", "pay_aug", "pay_jul", "pay_jun", "pay_may", "pay_apr"]
BILL = ["bill_sep", "bill_aug", "bill_jul", "bill_jun", "bill_may", "bill_apr"]
PAID = ["paid_sep", "paid_aug", "paid_jul", "paid_jun", "paid_may", "paid_apr"]
INPUT_COLUMNS = ["account_id", "limit_bal", "sex_code", "education_code", "marriage_code", "age", *PAY, *BILL, *PAID]

# Documented in the UCI description; anything else in these fields is a warning, not a block
DOCUMENTED_EDUCATION = [1, 2, 3, 4]
DOCUMENTED_MARRIAGE = [1, 2, 3]
UNDOCUMENTED_SHARE_LIMIT = 0.02

BLOCK = pb.Thresholds(error=1)
WARN = pb.Thresholds(warning=UNDOCUMENTED_SHARE_LIMIT)


@dataclass
class ContractResult:
    ok: bool
    warnings: int
    blocking_failures: int
    failed_rows: int
    steps: list[dict]
    validation: pb.Validate

    def summary(self) -> dict:
        return {
            "ok": self.ok,
            "warnings": self.warnings,
            "blocking_failures": self.blocking_failures,
            "failed_cells": self.failed_rows,
            "steps": self.steps,
        }


def build(frame: pd.DataFrame, name: str = "accounts", require_label: bool = True) -> pb.Validate:
    v = pb.Validate(data=frame, tbl_name=name, label=f"duecheck contract: {name}")
    v = v.col_exists(columns=INPUT_COLUMNS, thresholds=BLOCK, brief="all input columns present")
    v = v.col_vals_not_null(columns=INPUT_COLUMNS, thresholds=BLOCK, brief="no missing inputs")
    v = v.rows_distinct(columns_subset=["account_id"], thresholds=BLOCK, brief="account_id is unique")
    v = v.col_vals_between(columns="limit_bal", left=1, right=5_000_000, thresholds=BLOCK, brief="limit is positive")
    v = v.col_vals_between(columns="age", left=18, right=100, thresholds=BLOCK, brief="adult age")
    v = v.col_vals_in_set(columns="sex_code", set=[1, 2], thresholds=BLOCK, brief="sex code known")
    v = v.col_vals_in_set(columns="education_code", set=list(range(0, 7)), thresholds=BLOCK, brief="education 0-6")
    v = v.col_vals_in_set(columns="marriage_code", set=[0, 1, 2, 3], thresholds=BLOCK, brief="marriage 0-3")
    v = v.col_vals_between(columns=PAY, left=-2, right=9, thresholds=BLOCK, brief="repayment status -2..9")
    v = v.col_vals_between(columns=BILL, left=-1_000_000, right=10_000_000, thresholds=BLOCK, brief="bill range")
    v = v.col_vals_between(columns=PAID, left=0, right=10_000_000, thresholds=BLOCK, brief="payments not negative")
    if require_label:
        v = v.col_vals_in_set(columns="default_next_month", set=[0, 1], thresholds=BLOCK, brief="label is 0/1")
    v = v.col_vals_in_set(
        columns="education_code", set=DOCUMENTED_EDUCATION, thresholds=WARN, brief="documented education code"
    )
    v = v.col_vals_in_set(
        columns="marriage_code", set=DOCUMENTED_MARRIAGE, thresholds=WARN, brief="documented marriage code"
    )
    return v


def check(frame: pd.DataFrame, name: str = "accounts", require_label: bool = True) -> ContractResult:
    missing = [c for c in INPUT_COLUMNS if c not in frame.columns]
    if missing:
        # pointblank cannot run value checks on absent columns; report the schema break on its own
        steps = [
            {
                "step": "all input columns present",
                "column": ", ".join(missing),
                "severity": "block",
                "n_failed": len(missing),
                "f_failed": 1.0,
                "passed": False,
            }
        ]
        v = pb.Validate(data=frame, tbl_name=name).col_exists(columns=INPUT_COLUMNS, thresholds=BLOCK).interrogate()
        return ContractResult(False, 0, 1, len(missing), steps, v)

    v = build(frame, name, require_label).interrogate()
    steps = []
    for row in v.validation_info:
        severity = "warn" if row.thresholds.warning is not None and row.thresholds.error is None else "block"
        failed = int(row.n_failed or 0)
        steps.append(
            {
                "step": row.brief,
                "column": str(row.column),
                "severity": severity,
                "n_failed": failed,
                "f_failed": round(float(row.f_failed or 0.0), 5),
                "passed": bool(row.warning is not True and row.error is not True),
            }
        )
    blocking = sum(1 for s in steps if s["severity"] == "block" and not s["passed"])
    warnings = sum(1 for s in steps if s["severity"] == "warn" and not s["passed"])
    failed_cells = sum(s["n_failed"] for s in steps if s["severity"] == "block")
    return ContractResult(blocking == 0, warnings, blocking, failed_cells, steps, v)


def html_report(result: ContractResult) -> str:
    return result.validation.get_tabular_report().as_raw_html()
