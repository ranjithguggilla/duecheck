from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from duecheck import metrics, splits


def _frame(con):
    return con.execute("SELECT account_id, fingerprint, default_next_month FROM clean_accounts").df()


def test_split_keeps_duplicates_together_and_rates_close(con):
    f = _frame(con)
    s = splits.assign(f)
    assert splits.crossing_groups(f, s) == 0
    shares = s.value_counts(normalize=True)
    assert abs(shares["train"] - 0.6) < 0.02 and abs(shares["test"] - 0.2) < 0.02
    rates = f.groupby(s.to_numpy())["default_next_month"].mean()
    assert rates.max() - rates.min() < 0.02


def test_crossing_counter_detects_a_spread_group():
    f = pd.DataFrame({"fingerprint": ["a", "a", "b"], "default_next_month": [0, 0, 1]})
    assert splits.crossing_groups(f, pd.Series(["train", "test", "train"])) == 1


def test_ece_known_values():
    y = np.array([0, 0, 1, 1])
    assert metrics.ece(y, np.array([0.0, 0.0, 1.0, 1.0]), bins=2) == 0.0
    assert np.isclose(metrics.ece(y, np.array([0.5, 0.5, 0.5, 0.5]), bins=1), 0.0)
    assert np.isclose(metrics.ece(y, np.array([0.2, 0.2, 0.6, 0.6]), bins=2), 0.3)


def test_psi_zero_for_same_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert metrics.psi(a, a) < 1e-9
    assert metrics.psi(a, a + 1.0) > 0.25
    assert metrics.psi(np.zeros(100), np.ones(100)) > 1.0  # constant feature falls back to category shares


def test_summary_and_threshold_counts():
    y = np.array([0, 0, 1, 1, 0])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.2])
    s = metrics.summary(y, p)
    assert np.isclose(s["roc_auc"], round(roc_auc_score(y, p), 4))
    c = metrics.at_threshold(y, p >= 0.3)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 0, 2)
    assert c["recall"] == 1.0 and c["precision"] == round(2 / 3, 4)


def test_stratified_bootstrap_keeps_both_classes():
    y = np.array([0] * 95 + [1] * 5)
    idx = metrics.bootstrap_indices(len(y), 50, 1, strata=y)
    assert all(y[i].sum() == 5 for i in idx)
