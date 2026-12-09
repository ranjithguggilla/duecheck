from __future__ import annotations

import numpy as np

from duecheck import contract


def test_clean_load_passes(stg):
    r = contract.check(stg)
    assert r.ok and r.blocking_failures == 0


def test_missing_column_blocks(stg):
    r = contract.check(stg.drop(columns=["bill_sep"]))
    assert not r.ok and r.blocking_failures == 1


def test_bad_values_block(stg):
    bad = stg.copy()
    bad["limit_bal"] = bad["limit_bal"].astype(float)
    bad.loc[0, "limit_bal"] = np.nan
    bad.loc[1, "education_code"] = 9
    bad.loc[2, "age"] = 7
    bad.loc[3, "paid_sep"] = -5
    r = contract.check(bad)
    failed = {s["step"] for s in r.steps if not s["passed"]}
    assert not r.ok
    assert {"no missing inputs", "education 0-6", "adult age", "payments not negative"} <= failed


def test_duplicate_ids_block(stg):
    dup = stg.copy()
    dup.loc[1, "account_id"] = dup.loc[0, "account_id"]
    assert not contract.check(dup).ok


def test_undocumented_codes_warn_but_pass(stg):
    many = stg.copy()
    many.loc[many.index[:300], "education_code"] = 0
    r = contract.check(many)
    assert r.ok and r.warnings >= 1


def test_label_optional_for_scoring(stg):
    r = contract.check(stg.drop(columns=["default_next_month"]), require_label=False)
    assert r.ok
