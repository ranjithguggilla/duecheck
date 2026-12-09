"""Candidate models. Every fitted step (clipping, scaling, encoding) sits inside the scikit-learn pipeline,
so nothing is learned from validation or test rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import SEED

NUMERIC = [
    "log_limit",
    "age",
    "delay_sep",
    "delay_aug",
    "delay_jul",
    "delay_jun",
    "delay_may",
    "delay_apr",
    "months_delayed",
    "max_delay",
    "months_no_use",
    "months_paid_full",
    "util_sep",
    "util_avg",
    "util_max",
    "util_trend",
    "pay_ratio_sep",
    "pay_ratio_avg",
    "paid_to_limit",
]
CATEGORICAL = ["education_group"]
FEATURES = NUMERIC + CATEGORICAL
EDUCATION_LEVELS = ["graduate", "university", "high_school", "other_or_unknown"]


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorise each column at quantiles learned on the training rows only."""

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.low_ = np.quantile(X, self.lower, axis=0)
        self.high_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class DelayRule(BaseEstimator, ClassifierMixin):
    """Lookup-table baseline: observed default rate by (September delay, months delayed), each capped at 3.

    This is roughly what a collections team would do by hand. The cell rates are smoothed toward the overall rate
    with `prior` pseudo-accounts so thin cells do not produce 0 or 1.
    """

    def __init__(self, prior: float = 20.0):
        self.prior = prior

    def _cells(self, X: pd.DataFrame) -> np.ndarray:
        a = np.minimum(np.asarray(X["delay_sep"], int), 3)
        b = np.minimum(np.asarray(X["months_delayed"], int), 3)
        return a * 4 + b

    def fit(self, X: pd.DataFrame, y):
        y = np.asarray(y, float)
        cells = self._cells(X)
        self.base_rate_ = float(y.mean())
        self.table_ = np.full(16, self.base_rate_)
        for c in range(16):
            mask = cells == c
            self.table_[c] = (y[mask].sum() + self.prior * self.base_rate_) / (mask.sum() + self.prior)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.table_[self._cells(X)]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _linear_preprocess() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("num", Pipeline([("clip", QuantileClipper()), ("scale", StandardScaler())]), NUMERIC),
            ("cat", OneHotEncoder(categories=[EDUCATION_LEVELS], handle_unknown="ignore"), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )


def logistic(class_weight: str | None = None) -> Pipeline:
    return Pipeline(
        [
            ("prep", _linear_preprocess()),
            (
                "model",
                LogisticRegressionCV(
                    Cs=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
                    cv=5,
                    scoring="neg_log_loss",
                    max_iter=2000,
                    class_weight=class_weight,
                    l1_ratios=(0.0,),
                    use_legacy_attributes=False,
                ),
            ),
        ]
    )


def tree() -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(categories=[EDUCATION_LEVELS], handle_unknown="ignore"), CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [("prep", prep), ("model", DecisionTreeClassifier(max_depth=4, min_samples_leaf=150, random_state=SEED))]
    )


def boosted() -> Pipeline:
    prep = ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC),
            (
                "cat",
                OrdinalEncoder(categories=[EDUCATION_LEVELS], handle_unknown="use_encoded_value", unknown_value=np.nan),
                CATEGORICAL,
            ),
        ],
        verbose_feature_names_out=False,
    )
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=600,
        max_leaf_nodes=15,
        min_samples_leaf=80,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        categorical_features=[len(NUMERIC)],
        random_state=SEED,
    )
    return Pipeline([("prep", prep), ("model", model)])


CANDIDATES = {
    "delay_rule": DelayRule,
    "logistic": logistic,
    "tree": tree,
    "boosted": boosted,
}


def make(name: str):
    return CANDIDATES[name]()


def fit(name: str, X: pd.DataFrame, y) -> object:
    return clone(make(name)).fit(X[FEATURES], np.asarray(y))


def predict(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X[FEATURES])[:, 1]


def logistic_weights(model: Pipeline) -> pd.Series:
    names = model.named_steps["prep"].get_feature_names_out()
    return pd.Series(model.named_steps["model"].coef_[0], index=names).sort_values(key=np.abs, ascending=False)
