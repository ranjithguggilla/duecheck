from __future__ import annotations

import json

import pytest
from starlette.testclient import TestClient

from duecheck import app as webapp
from duecheck import service

PNGS = {"data_quality", "roc_pr", "calibration", "cost_curve", "segments", "monitoring", "importance"}


def test_run_writes_every_output(home):
    paths, m = home
    saved = json.loads((paths.artifacts / "metrics.json").read_text())
    assert saved["selection"]["champion"] == m["selection"]["champion"]
    assert {p.stem for p in paths.assets.glob("*.png")} == PNGS
    for name in ("data_quality.md", "segments.md", "monitoring.md", "contract.html"):
        assert (paths.reports / name).stat().st_size > 200
    assert (paths.artifacts / "scoring_bundle.joblib").exists()


def test_leakage_guards_hold(home):
    _, m = home
    assert m["splits"]["duplicate_groups_crossing"] == 0
    assert abs(m["sanity_shuffled_label_test_auc"]["mean"] - 0.5) < 0.07
    assert m["calibration"]["fit_on"] == "out-of-fold training scores"


def test_selection_and_policy_are_consistent(home):
    _, m = home
    sel = m["selection"]
    assert sel["champion"] in sel["valid_auc"]
    assert sel["valid_auc"][sel["champion"]] >= sel["valid_auc"][sel["best"]] - sel["se_best"]
    d = m["decision"]
    assert d["policy"] in ("threshold", "expected_value")
    assert d["test"]["approve_all"]["declined"] == 0


def test_monitoring_catches_the_planted_batches(home):
    _, m = home
    status = {r["batch"]: r["status"] for r in m["monitoring"]}
    assert status["corrupted_fields"] == "blocked"
    assert status["undocumented_codes"] in ("warn", "alert")
    assert status["shifted_population"] in ("warn", "alert")
    assert sum(status[f"clean_{k}"] == "ok" for k in range(1, 7)) >= 5


@pytest.fixture(scope="module")
def bundle(home):
    paths, _ = home
    return service.load(paths)


def test_score_one_returns_decision_and_reasons(bundle):
    out = service.score_one(bundle, webapp.EXAMPLE)
    assert out["ok"] and out["decision"] in ("approve", "decline")
    assert 0 < out["pd"] < 1 and len(out["reasons"]) <= 4
    assert all(r["impact"] > 0 and r["text"] for r in out["reasons"])


def test_score_rejects_missing_and_garbage(bundle):
    missing = dict(webapp.EXAMPLE)
    missing.pop("bill_sep")
    assert not service.score_one(bundle, missing)["ok"]
    garbage = dict(webapp.EXAMPLE, age="forty")
    out = service.score_one(bundle, garbage)
    assert not out["ok"] and any(s["step"] == "no missing inputs" for s in out["failed_steps"])


def test_riskier_history_raises_pd(bundle):
    calm = dict(webapp.EXAMPLE, pay_sep=-1, pay_aug=-1, paid_sep=45500)
    assert service.score_one(bundle, webapp.EXAMPLE)["pd"] > service.score_one(bundle, calm)["pd"]


def test_pure_view_functions(home, bundle):
    _, m = home
    rows = dict(webapp.overview_rows(m))
    assert rows["champion (one-SE rule on validation)"] == m["selection"]["champion"]
    assert len(webapp.monitor_rows(m)) == len(m["monitoring"])
    assert webapp.form_to_payload({"age": "30", "limit_bal": "x"}) == {"age": 30}


def test_pages_render(home):
    paths, _ = home
    client = TestClient(webapp.build_app(paths))
    assert "Baseline credit-risk scoring" in client.get("/").text
    assert "corrupted_fields" in client.get("/monitor").text
    assert "limit_bal" in client.get("/score").text
    ok = client.post("/score", data={k: str(v) for k, v in webapp.EXAMPLE.items()})
    assert "Decision:" in ok.text
    bad = client.post("/score", data={"age": "30"})
    assert "rejected by the data contract" in bad.text
