from __future__ import annotations

import numpy as np
import pytest
from conftest import PLANTED_DUPLICATE_COPIES, PLANTED_EDUCATION_UNDOCUMENTED

from duecheck import profile, service, warehouse


def test_views_and_load_log(con, book):
    assert con.execute("SELECT count(*) FROM account_features").fetchone()[0] == len(book)
    assert con.execute("SELECT n_rows FROM load_log").fetchone()[0] == len(book)


def test_table_rejects_unknown_names(con):
    with pytest.raises(ValueError):
        warehouse.table(con, "raw_accounts; DROP TABLE load_log")


def test_single_row_features_match_the_warehouse(con, stg):
    """Training and scoring run the same SQL, so one account scored alone gets identical features."""
    full = warehouse.table(con, "account_features").set_index("account_id")
    one = warehouse.features_for(service.to_raw(stg.iloc[[17]])).set_index("account_id")
    row = one.index[0]
    for col in one.columns:
        a, b = one.loc[row, col], full.loc[row, col]
        assert a == b or (isinstance(a, float) and np.isclose(a, b)), col


def test_feature_definitions(con):
    f = con.execute(
        "SELECT delay_sep, months_delayed, max_delay, pay_ratio_sep FROM account_features "
        "JOIN stg_accounts USING (account_id) WHERE pay_sep = 2 LIMIT 1"
    ).fetchone()
    assert f[0] == 2 and f[1] >= 1 and f[2] >= 2 and 0 <= f[3] <= 2


def test_profile_finds_planted_quirks(con, book):
    p = profile.profile(con)
    assert p["rows"] == len(book)
    assert p["null_cells"] == 0
    assert p["duplicate_extra_rows"] >= PLANTED_DUPLICATE_COPIES
    assert p["undocumented_education"] == PLANTED_EDUCATION_UNDOCUMENTED
    assert p["positives"] == int(book["default payment next month"].sum())
    md = profile.markdown(p)
    assert "Data-quality report" in md and "pay_sep" in md
