"""DuckDB warehouse: raw load with a load log, then the SQL views in sql/ applied in order."""

from __future__ import annotations

import datetime as dt
from importlib import resources
from pathlib import Path

import duckdb
import pandas as pd

RAW_COLUMNS = (
    ["ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
    + ["default payment next month"]
)
SQL_FILES = ("01_staging.sql", "02_clean.sql", "03_features.sql")


def read_workbook(path: Path) -> pd.DataFrame:
    """The .xls has a title row above the real header, hence header=1. xlrd reads the legacy format."""
    df = pd.read_excel(path, header=1, engine="xlrd")
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"workbook is missing columns: {missing}")
    return df[RAW_COLUMNS]


def sql_text(name: str) -> str:
    return resources.files("duecheck").joinpath("sql", name).read_text()


def apply_views(con: duckdb.DuckDBPyConnection) -> None:
    for name in SQL_FILES:
        con.execute(sql_text(name))


def connect(path: Path | str = ":memory:") -> duckdb.DuckDBPyConnection:
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path))


def load_frame(con: duckdb.DuckDBPyConnection, frame: pd.DataFrame, source: str, digest: str = "") -> int:
    """Replace raw_accounts with `frame`, log the load, rebuild the views. Returns the row count."""
    frame = frame[RAW_COLUMNS]
    con.register("incoming", frame)
    con.execute("CREATE OR REPLACE TABLE raw_accounts AS SELECT * FROM incoming")
    con.unregister("incoming")
    con.execute(
        """CREATE TABLE IF NOT EXISTS load_log (
               loaded_at TIMESTAMP, source VARCHAR, sha256 VARCHAR, n_rows INTEGER)"""
    )
    con.execute(
        "INSERT INTO load_log VALUES (?, ?, ?, ?)",
        [dt.datetime.now(dt.UTC).replace(tzinfo=None), source, digest, len(frame)],
    )
    apply_views(con)
    return len(frame)


def features_for(frame: pd.DataFrame) -> pd.DataFrame:
    """Run the same SQL views on a few raw rows (used for scoring requests and monitoring batches)."""
    con = connect()
    try:
        con.register("incoming", frame[RAW_COLUMNS])
        con.execute("CREATE TABLE raw_accounts AS SELECT * FROM incoming")
        apply_views(con)
        return table(con, "account_features")
    finally:
        con.close()


def table(con: duckdb.DuckDBPyConnection, name: str) -> pd.DataFrame:
    if name not in {"raw_accounts", "stg_accounts", "clean_accounts", "account_features", "load_log"}:
        raise ValueError(f"unknown table {name}")
    return con.execute(f"SELECT * FROM {name} ORDER BY 1").df()
