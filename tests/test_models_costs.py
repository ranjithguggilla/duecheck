from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from duecheck import calibration, costs, models
from duecheck.config import PROTECTED, Economics


@pytest.fixture()
def feats(con):
    return con.execute(
        "SELECT f.*, c.default_next_month FROM account_features f JOIN clean_accounts c USING (account_id)"
    ).df()


def test_protected_fields_never_reach_the_model():
    assert not set(PROTECTED) & set(models.FEATURES)


def test_preprocessing_learns_from_training_rows_only(feats):
    train, other = feats.iloc[:2000], feats.iloc[2000:].copy()
    other["age"] = other["age"] + 40  # anything learned from these rows would shift the scaler
    m = models.fit("logistic", train, train["default_next_month"])
    scaler = m.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
    clip = m.named_steps["prep"].named_transformers_["num"].named_steps["clip"]
    age = models.NUMERIC.index("age")
    clipped = np.clip(train["age"], clip.low_[age], clip.high_[age])
    assert np.isclose(scaler.mean_[age], clipped.mean())
    assert clip.high_[age] <= train["age"].max()


@pytest.mark.parametrize("name", list(models.CANDIDATES))
def test_every_candidate_beats_chance(feats, name):
    train, test = feats.iloc[:3000], feats.iloc[3000:]
    m = models.fit(name, train, train["default_next_month"])
    p = models.predict(m, test)
    from sklearn.metrics import roc_auc_score

    assert ((p > 0) & (p < 1)).all()
    assert roc_auc_score(test["default_next_month"], p) > 0.6


def test_delay_rule_smooths_thin_cells():
    X = pd.DataFrame({"delay_sep": [0, 0, 3], "months_delayed": [0, 0, 3]})
    r = models.DelayRule(prior=10).fit(X, [0, 1, 1])
    p = r.predict_proba(X)[:, 1]
    assert 0 < p[2] < 1 and p[2] > p[0]


@pytest.mark.parametrize("method", calibration.METHODS)
def test_calibrators_return_probabilities(method):
    rng = np.random.default_rng(0)
    s = rng.random(2000)
    y = (rng.random(2000) < s**2).astype(int)
    cal = calibration.Calibrator(method).fit(s, y)
    out = cal.transform(np.array([0.05, 0.5, 0.95]))
    assert ((out > 0) & (out < 1)).all() and out[0] < out[2]
    band = cal.interval(np.array([0.2, 0.8]))
    if method == "venn_abers":
        assert (band[:, 0] <= band[:, 1]).all()
    else:
        assert band is None


def test_unknown_calibration_method():
    with pytest.raises(ValueError):
        calibration.Calibrator("magic")


def test_account_costs_follow_the_stated_formula():
    e = Economics()
    f = pd.DataFrame({"balance": [20_000.0, 0.0], "limit_bal": [50_000.0, 10_000.0], "avg_balance": [10_000.0, 0.0]})
    loss, margin = costs.account_costs(f, e)
    assert np.isclose(loss[0], e.roll_rate * e.lgd * e.ccf * 30_000)
    assert np.isclose(margin[0], e.relationship_value + e.margin_rate * 10_000 * (1 + e.attrition * e.lifetime_years))
    assert np.isclose(margin[1], e.relationship_value)


def test_threshold_and_expected_value_rules():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.6, 0.3, 0.1])
    loss = np.array([100.0, 100.0, 100.0, 100.0])
    margin = np.array([10.0, 10.0, 10.0, 10.0])
    t = costs.choose_threshold(y, p, loss, margin)
    assert 0.3 < t <= 0.6
    c = costs.policy_cost(y, p >= t, loss, margin)
    assert c["total_cost"] == 0
    ev = costs.expected_value_decline(p, loss, margin)
    assert ev.tolist() == [True, True, True, True]  # 0.1 * 100 > 0.9 * 10 is just true
    assert costs.expected_value_decline(p, loss, margin, k=2.0).tolist() == [True, True, True, False]
