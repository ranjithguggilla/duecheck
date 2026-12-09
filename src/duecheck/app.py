"""FastHTML pages: results overview, one-account scoring with reasons, and the monitoring replay.

The tables are built by pure functions (`overview_rows`, `monitor_rows`, `form_to_payload`, `score_view`) that the
tests call directly; the routes only wire them up.
"""

from __future__ import annotations

import json

from fasthtml.common import (
    H2,
    H3,
    A,
    Button,
    Div,
    Form,
    Input,
    Label,
    Li,
    Nav,
    P,
    Strong,
    Table,
    Td,
    Th,
    Titled,
    Tr,
    Ul,
    fast_app,
)

from . import service
from .config import Paths
from .contract import INPUT_COLUMNS

EXAMPLE = {
    "limit_bal": 50000,
    "sex_code": 2,
    "education_code": 2,
    "marriage_code": 2,
    "age": 26,
    "pay_sep": 2,
    "pay_aug": 2,
    "pay_jul": 0,
    "pay_jun": 0,
    "pay_may": 0,
    "pay_apr": 0,
    "bill_sep": 46800,
    "bill_aug": 45500,
    "bill_jul": 44100,
    "bill_jun": 41200,
    "bill_may": 39800,
    "bill_apr": 38000,
    "paid_sep": 0,
    "paid_aug": 1600,
    "paid_jul": 1500,
    "paid_jun": 1500,
    "paid_may": 1400,
    "paid_apr": 1400,
}
FORM_FIELDS = [c for c in INPUT_COLUMNS if c != "account_id"]


def overview_rows(metrics: dict) -> list[tuple[str, str]]:
    champ = metrics["selection"]["champion"]
    t = metrics["test"][f"{champ}_calibrated"]
    d = metrics["decision"]
    chosen = "champion_expected_value" if d["policy"] == "expected_value" else "champion_threshold"
    pol = d["test"][chosen]
    return [
        ("champion (one-SE rule on validation)", champ),
        ("test ROC-AUC / PR-AUC", f"{t['roc_auc']:.3f} / {t['pr_auc']:.3f}"),
        ("test ECE / Brier", f"{t['ece']:.4f} / {t['brier']:.4f}"),
        ("calibration map", metrics["calibration"]["choice"]),
        ("decision policy", d["policy"].replace("_", " ")),
        (
            "test decline rate / recall / precision",
            f"{pol['decline_rate']:.1%} / {pol['recall']:.1%} / {pol['precision']:.1%}",
        ),
        ("test cost vs approve-all (NT$)", f"{pol['total_cost']:,} vs {d['test']['approve_all']['total_cost']:,}"),
        ("segment flags", ", ".join(metrics["segment_flags"]) or "none"),
    ]


def monitor_rows(metrics: dict) -> list[list[str]]:
    rows = []
    for r in metrics["monitoring"]:
        psi = "-" if r.get("score_psi") is None else f"{r['score_psi']:.3f} / {r['max_feature_psi']:.3f}"
        rows.append([r["batch"], str(r["rows"]), r["status"], r["detail"], psi])
    return rows


def form_to_payload(form: dict) -> dict:
    """Form strings to numbers. Blank or non-numeric fields are left out, so the contract rejects the request."""
    payload = {}
    for k in FORM_FIELDS:
        v = str(form.get(k, "")).strip()
        try:
            payload[k] = float(v) if "." in v else int(v)
        except ValueError:
            continue
    return payload


def score_view(result: dict):
    if not result["ok"]:
        items = [Li(f"{s['step']} ({s['column']}): {s['n_failed']} failing") for s in result["failed_steps"]]
        return Div(H3("Request rejected by the data contract"), Ul(*items))
    reasons = [Li(f"{r['text']} (+{r['impact']:.1%} PD)") for r in result["reasons"]] or [Li("no strong risk drivers")]
    interval = result.get("pd_interval")
    band = f" (Venn-ABERS band {interval[0]:.1%} to {interval[1]:.1%})" if interval else ""
    return Div(
        H3(f"Decision: {result['decision']}"),
        P(Strong(f"Probability of default next month {result['pd']:.1%}"), band),
        P(f"Unused limit that a freeze would protect: NT${result['unused_limit']:,}"),
        P("Main reasons the PD is above a typical account:"),
        Ul(*reasons),
        P(f"Model {result['model']} v{result['version']}, policy {result['policy']}"),
    )


def _table(header: list[str], rows: list[list[str]]):
    return Table(Tr(*[Th(h) for h in header]), *[Tr(*[Td(c) for c in r]) for r in rows])


def build_app(paths: Paths | None = None):
    paths = paths or Paths()
    app, rt = fast_app(pico=True, live=False)
    state: dict = {}

    def metrics() -> dict:
        if "metrics" not in state:
            state["metrics"] = json.loads((paths.artifacts / "metrics.json").read_text())
        return state["metrics"]

    def bundle() -> service.ScoringBundle:
        if "bundle" not in state:
            state["bundle"] = service.load(paths)
        return state["bundle"]

    nav = Nav(
        Ul(Li(A("Overview", href="/")), Li(A("Score an account", href="/score")), Li(A("Monitoring", href="/monitor")))
    )

    @rt("/", methods=["get"])
    def overview():
        rows = [[k, v] for k, v in overview_rows(metrics())]
        return Titled("duecheck", nav, H2("Baseline credit-risk scoring"), _table(["measure", "value"], rows))

    @rt("/monitor", methods=["get"])
    def monitor_page():
        rows = monitor_rows(metrics())
        return Titled(
            "duecheck monitoring", nav, _table(["batch", "rows", "status", "detail", "PSI score / feature"], rows)
        )

    @rt("/score", methods=["get"])
    def score_form():
        fields = [Label(k, Input(name=k, value=str(EXAMPLE[k]))) for k in FORM_FIELDS]
        return Titled("Score an account", nav, Form(*fields, Button("Score"), method="post", action="/score"))

    @rt("/score", methods=["post"])
    async def score_post(req):
        form = dict(await req.form())
        result = service.score_one(bundle(), form_to_payload(form))
        return Titled("Score", nav, score_view(result), A("Score another", href="/score"))

    return app
