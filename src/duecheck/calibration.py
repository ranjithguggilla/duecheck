"""Calibration maps fitted on out-of-fold training predictions, compared on the validation split.

Out-of-fold scores keep validation clean for model choice and the threshold. Four maps are compared against no
calibration at all: Platt scaling, isotonic regression, beta calibration and Venn-ABERS. Venn-ABERS also returns a
probability interval per account, which the scoring service passes on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from betacal import BetaCalibration
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from venn_abers import VennAbers

from . import models
from .config import SEED

EPS = 1e-6


def out_of_fold(name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, folds: int = 5) -> np.ndarray:
    oof = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    for tr, te in cv.split(X, y, groups):
        m = clone(models.make(name)).fit(X.iloc[tr][models.FEATURES], y[tr])
        oof[te] = m.predict_proba(X.iloc[te][models.FEATURES])[:, 1]
    return oof


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Calibrator:
    """Fit on (score, label) pairs; transform scores to probabilities."""

    def __init__(self, method: str):
        if method not in METHODS:
            raise ValueError(f"unknown calibration method {method}")
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> Calibrator:
        p, y = np.asarray(p, float), np.asarray(y, int)
        if self.method == "platt":
            self.model_ = LogisticRegression(C=1e6).fit(_logit(p).reshape(-1, 1), y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p, y)
        elif self.method == "beta":
            self.model_ = BetaCalibration(parameters="abm").fit(np.clip(p, EPS, 1 - EPS).reshape(-1, 1), y)
        elif self.method == "venn_abers":
            self.model_ = VennAbers()
            self.model_.fit(np.column_stack([1 - p, p]), y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, float)
        if self.method == "none":
            out = p
        elif self.method == "platt":
            out = self.model_.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            out = self.model_.predict(p)
        elif self.method == "beta":
            out = self.model_.predict(np.clip(p, EPS, 1 - EPS).reshape(-1, 1))
        else:
            out = self.model_.predict_proba(np.column_stack([1 - p, p]))[0][:, 1]
        return np.clip(np.asarray(out, float), EPS, 1 - EPS)

    def interval(self, p: np.ndarray) -> np.ndarray | None:
        """Venn-ABERS lower/upper probability per row; None for the other methods."""
        if self.method != "venn_abers":
            return None
        p = np.asarray(p, float)
        return np.asarray(self.model_.predict_proba(np.column_stack([1 - p, p]))[1], float)


METHODS = ("none", "platt", "isotonic", "beta", "venn_abers")
