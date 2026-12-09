from __future__ import annotations

from pathlib import Path

import sqlfluff

ROOT = Path(__file__).resolve().parents[1]


def test_sql_views_pass_the_linter():
    for path in sorted((ROOT / "src" / "duecheck" / "sql").glob("*.sql")):
        violations = sqlfluff.lint(path.read_text(), config_path=str(ROOT / ".sqlfluff"))
        assert violations == [], f"{path.name}: {violations[:3]}"
