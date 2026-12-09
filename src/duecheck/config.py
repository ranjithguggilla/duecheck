"""Paths, the pinned data source, split settings and the economics behind the decision threshold."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

HOME = Path(os.environ.get("DUECHECK_HOME", ".")).resolve()

# Pinned public copy of the UCI "default of credit card clients" workbook (Yeh & Lien, 2009).
SOURCE_REPO = "https://github.com/robertofranceschi/Default-Credit-Card-Prediction"
SOURCE_COMMIT = "974f9031a0847b532212cba37192c12b990c4ca5"
SOURCE_FILE = "dataset/default of credit card clients.xls"
SOURCE_SHA256 = "c76095b2a65c6e1b0ef6bdfab785346065b02f3f50cab6751d5a46b4c01c9e44"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"

RAW_NAME = "default_of_credit_card_clients.xls"
SEED = 2005

# Fields the model may see. SEX and MARRIAGE are kept for segment checks only.
PROTECTED = ("sex", "marriage")
SEGMENT_COLUMNS = ("sex", "marriage", "education_group", "age_band", "limit_band")


@dataclass(frozen=True)
class Paths:
    home: Path = HOME

    @property
    def raw_dir(self) -> Path:
        return self.home / "data" / "raw"

    @property
    def raw_file(self) -> Path:
        return self.raw_dir / RAW_NAME

    @property
    def warehouse(self) -> Path:
        return self.home / "data" / "duecheck.duckdb"

    @property
    def artifacts(self) -> Path:
        return self.home / "artifacts"

    @property
    def assets(self) -> Path:
        return self.home / "assets"

    @property
    def reports(self) -> Path:
        return self.home / "reports"


@dataclass(frozen=True)
class Economics:
    """Assumptions used to price a wrong decision. All money is in NT$ (the data's currency).

    The decision is a line review on an existing card account before next month's payment: leave the line open
    (approve) or freeze the unused limit and start early contact (decline). Losses on balances already drawn happen
    whichever way the decision goes, so only what the decision changes is priced.
    """

    lgd: float = 0.75  # share of exposure lost when an unsecured card account is charged off
    ccf: float = 0.50  # share of the unused limit a defaulting account draws if the line stays open
    roll_rate: float = 0.35  # share of next-month defaults that end in charge-off
    margin_rate: float = 0.08  # 12-month net margin on the average balance of an account that stays good
    attrition: float = 0.25  # share of wrongly frozen good customers who leave
    lifetime_years: float = 3.0  # years of margin lost when one of them leaves
    relationship_value: float = 1500.0  # NT$ per wrongly frozen account: servicing, complaint handling, goodwill
    twd_per_usd: float = 32.2  # 2005 average exchange rate, only for the USD figures in the readout

    notes: tuple[str, ...] = field(
        default=(
            "Missed default (approved, then defaults): roll_rate x LGD x CCF x unused limit, the drawdown a freeze "
            "would have stopped.",
            "Wrong decline (frozen, stays good): relationship_value + margin_rate x 6-month average balance x "
            "(1 + attrition x lifetime_years).",
            "Correct decisions cost nothing extra; balance losses that happen either way are left out.",
        )
    )


@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.60
    valid: float = 0.20
    test: float = 0.20
    seed: int = SEED


BOOTSTRAP = 1000
ONE_SE_ORDER = ("delay_rule", "logistic", "tree", "boosted")  # simplest first
