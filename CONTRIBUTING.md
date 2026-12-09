# Contributing

Thanks for taking a look. Issues and focused pull requests are welcome, especially for reproducibility, data
validation, documentation accuracy, and tests.

## Set up locally

Use Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Checks before opening a pull request

```bash
ruff check .
ruff format --check .
sqlfluff lint src/duecheck/sql
pytest -q
```

The test suite uses a synthetic dataset and does not require the UCI workbook. For changes that affect reported
results, rerun `duecheck run` with the pinned dataset and update the README, `STATUS.md`, and related reports from
the generated artifacts. Keep test-set data out of model selection and any fitted preprocessing.

## Data and generated files

Do not commit the downloaded workbook, the DuckDB database, local credentials, or the generated scoring bundle.
The source workbook is publicly available under CC BY 4.0; its source and checksum are documented in
[`data/README.md`](data/README.md). Never add private customer data or credentials to an issue or pull request.

Keep changes focused, explain the reason for behavior changes, and include a regression test when changing runtime
behavior. This project is not a production credit-decision service; contributions should preserve that limitation
in user-facing documentation.
