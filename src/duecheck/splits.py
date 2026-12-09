"""Train / validation / test assignment that keeps identical accounts together and preserves the default rate.

The UCI file is a single snapshot (September 2005 history, October outcome), so there is no later period to hold
out. The two leaks a random split can still produce are handled here: identical feature rows landing on both sides
(grouped by fingerprint) and a test default rate that drifts from training by chance (stratified).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import SplitConfig


def assign(frame: pd.DataFrame, cfg: SplitConfig | None = None) -> pd.Series:
    """Return 'train' / 'valid' / 'test' per row. Five grouped, stratified folds: 3 train, 1 valid, 1 test."""
    cfg = cfg or SplitConfig()
    y = frame["default_next_month"].to_numpy()
    groups = frame["fingerprint"].to_numpy()
    folds = np.empty(len(frame), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(frame)), y, groups)):
        folds[idx] = k
    labels = np.where(folds == 0, "test", np.where(folds == 1, "valid", "train"))
    return pd.Series(labels, index=frame.index, name="split")


def crossing_groups(frame: pd.DataFrame, split: pd.Series) -> int:
    """Number of duplicate fingerprints that appear in more than one split (must be zero)."""
    counts = pd.DataFrame({"fp": frame["fingerprint"].to_numpy(), "split": split.to_numpy()})
    return int((counts.groupby("fp")["split"].nunique() > 1).sum())


def naive_crossing(frame: pd.DataFrame, seed: int) -> int:
    """How many duplicate groups a plain random 60/20/20 split would have spread across splits."""
    rng = np.random.default_rng(seed)
    u = rng.random(len(frame))
    naive = pd.Series(np.where(u < 0.6, "train", np.where(u < 0.8, "valid", "test")), index=frame.index)
    return crossing_groups(frame, naive)
