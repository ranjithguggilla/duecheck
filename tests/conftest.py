"""Synthetic card book with the same columns as the UCI workbook, plus planted quirks the checks must find."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from duecheck import pipeline, warehouse
from duecheck.config import Paths

PLANTED_DUPLICATE_COPIES = 6
PLANTED_EDUCATION_UNDOCUMENTED = 40


def synthetic_book(n: int = 8000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    risk = rng.normal(size=n)
    limit = rng.choice([10_000, 30_000, 50_000, 80_000, 120_000, 200_000, 360_000, 500_000], size=n)
    age = np.clip(rng.normal(36, 9, n).round(), 21, 75).astype(int)
    df = pd.DataFrame({"ID": np.arange(1, n + 1), "LIMIT_BAL": limit, "AGE": age})
    df["SEX"] = rng.choice([1, 2], n)
    df["EDUCATION"] = rng.choice([1, 2, 3, 4], n, p=[0.35, 0.45, 0.17, 0.03])
    df["MARRIAGE"] = rng.choice([1, 2, 3], n, p=[0.45, 0.53, 0.02])
    late = risk[:, None] + rng.normal(0, 0.8, (n, 6))
    status = np.where(late > 1.6, 2, np.where(late > 0.3, 0, np.where(late > -0.8, -1, -2)))
    for k, col in enumerate(["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]):
        df[col] = status[:, k]
    util = np.clip(0.4 + 0.25 * risk[:, None] + rng.normal(0, 0.15, (n, 6)), -0.05, 1.2)
    for k in range(6):
        df[f"BILL_AMT{k + 1}"] = (util[:, k] * limit).round()
        paid_share = np.clip(0.5 - 0.3 * risk + rng.normal(0, 0.2, n), 0, 1.5)
        df[f"PAY_AMT{k + 1}"] = (np.maximum(util[:, k], 0) * limit * paid_share * 0.3).round()
    logit = -1.6 + 1.3 * risk - 0.25 * np.log(limit / 100_000)
    df["default payment next month"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    # planted: exact copies of a few accounts under new ids, and undocumented education codes
    copies = df.iloc[:PLANTED_DUPLICATE_COPIES].copy()
    copies["ID"] = np.arange(n + 1, n + 1 + PLANTED_DUPLICATE_COPIES)
    df = pd.concat([df, copies], ignore_index=True)
    df.loc[df.index[100 : 100 + PLANTED_EDUCATION_UNDOCUMENTED], "EDUCATION"] = 5
    return df[warehouse.RAW_COLUMNS]


@pytest.fixture(scope="session")
def book() -> pd.DataFrame:
    return synthetic_book()


@pytest.fixture(scope="session")
def home(tmp_path_factory, book):
    """Run the whole pipeline once on the synthetic book; tests read its outputs."""
    root = tmp_path_factory.mktemp("home")
    paths = Paths(home=root)
    metrics = pipeline.run(paths, frame=book, reps=40)
    return paths, metrics


@pytest.fixture()
def con(book):
    c = warehouse.connect()
    warehouse.load_frame(c, book, "synthetic")
    yield c
    c.close()


@pytest.fixture()
def stg(con) -> pd.DataFrame:
    return con.execute("SELECT * FROM stg_accounts ORDER BY account_id").df()
