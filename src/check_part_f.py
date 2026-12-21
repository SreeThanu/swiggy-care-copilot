"""Part F acceptance checks: every criterion in the brief as an assertion.

Run from the repository root (after the Part F commands in README):
    python -m src.check_part_f
Prints PASS or FAIL for each check and exits with status 1 if any fail.
The API is exercised in-process with FastAPI's TestClient; the request log
in docs/api_log.md comes from a real server run (python -m src.api_log).
"""
import ast
import re
import tempfile
from importlib import metadata
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

import app as api
from src import part_f_readme, part_f_reports
from src.check_part_b import check_requirements_pinned
from src.config import API_LOG, API_RESULTS, ORDERS_CLEAN, PROJECT_ROOT, RANDOM_STATE, TARGET
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one

README_HEADINGS = ["## Results summary", "## Model card", "## Monitoring and retraining",
                   "## Versioning", "## Responsible AI checklist"]
MODEL_CARD_PARTS = ["### Intended use", "### Data", "synthetic", "### Metrics", "### Fairness",
                    "### Known limitations", "### Human oversight"]
CHECKLIST_ITEMS = ["Data representativeness", "Missing data and outliers handled",
                   "Bias evaluated on all groups", "Stability under cross-validation",
                   "Explainability", "Privacy", "Human oversight for high-risk decisions",
                   "Continuous monitoring"]
REQUIRED_LIMITATIONS = [
    ("misroutes conversational messages", ["turn 1", "turn 3", "scenario 1"]),
    ("Retrieval misses", ["Q1 (", "Q12 ("]),
    ("Choices made on the test set", ["RISK_THRESHOLD", "routing classifier"]),
    ("chosen on the same 15 questions", ["MIN_SCORE"]),
    ("Small Tier-2 sample", ["test orders"]),
    ("Statistics computed on all rows", ["median fills", "customer segments"]),
]
API_PACKAGES = ["fastapi", "uvicorn", "pydantic", "httpx"]


def sample_order(order_id="ORD000266"):
    orders = pd.read_csv(ORDERS_CLEAN)
    row = orders.loc[orders["order_id"] == order_id].drop(columns=[TARGET]).iloc[0]
    return {key: (value.item() if hasattr(value, "item") else value) for key, value in row.items()}


def load_state():
    client = TestClient(api.app)
    client.__enter__()                     # runs the start-up (lifespan) once
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    return {"client": client, "readme": readme, "log": API_LOG.read_text(encoding="utf-8"),
            "results": part_f_reports.load_json(API_RESULTS)}


def readme_section(readme, heading):
    after = readme.split(heading, 1)[1]
    return re.split(r"\n## ", after, maxsplit=1)[0]


# --------------------------------------------------------------- the checks
def check_four_endpoints(s):
    routes = {(route.path, method) for route in api.app.routes
              for method in getattr(route, "methods", set())}
    for path, method in [("/health", "GET"), ("/predict-risk", "POST"), ("/triage", "POST"), ("/ask", "POST")]:
        assert (path, method) in routes, (path, method)


def check_models_loaded_at_startup(s):
    assert load_model.cache_info().currsize >= 1, "model not loaded during start-up"
    tree = ast.parse((PROJECT_ROOT / "app.py").read_text(encoding="utf-8"))
    first_import = next(node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom)))
    names = ([a.name for a in first_import.names] if isinstance(first_import, ast.Import)
             else [first_import.module])
    assert names[0].split(".")[0] == "src", "app.py must import src before torch or xgboost load"


def check_health(s):
    body = s["client"].get("/health").json()
    assert body["status"] == "ok" and body["model_version"] == "v2"


def check_predict_risk(s):
    order = sample_order()
    body = s["client"].post("/predict-risk", json=order).json()
    assert abs(body["risk_probability"] - predict_one(order)) < 1e-12
    assert body["risk_threshold"] == RISK_THRESHOLD
    assert body["flagged"] == (body["risk_probability"] >= RISK_THRESHOLD)


def check_triage_and_ask(s):
    client = s["client"]
    triage = client.post("/triage", json={"text": "my order has not arrived and it is late"}).json()
    assert triage["category"] == "late_delivery" and 0 < triage["confidence"] <= 1
    client.post("/ask", json={"message": "My order ORD000266 was very late.", "session_id": "check-a"})
    remembered = client.post("/ask", json={"message": "Will I get any compensation for it?",
                                            "session_id": "check-a"}).json()
    assert "104 minutes" in remembered["answer"] and "INR 100" in remembered["answer"]
    assert remembered["turn"] == 2 and remembered["trace"]
    fresh = client.post("/ask", json={"message": "Will I get any compensation for it?",
                                       "session_id": "check-b"}).json()
    assert fresh["turn"] == 1 and "ORD000266" not in fresh["answer"], "sessions are not separate"


def check_invalid_payloads(s):
    client = s["client"]
    order = sample_order()
    bad_orders = [{k: v for k, v in order.items() if k != "customer_id"},
                  {**order, "items_count": "three"}, {**order, "payment_mode": "Bitcoin"},
                  {**order, "order_id": "ORD26"}, {**order, "extra_field": 1}, {}, [1, 2]]
    for body in bad_orders:
        assert client.post("/predict-risk", json=body).status_code == 422, body
    for body in [{"text": "   "}, {"text": 5}, {}, {"ticket": "late"}]:
        assert client.post("/triage", json=body).status_code == 422, body
    for body in [{"message": "hi"}, {"session_id": "x"}, {"message": 3, "session_id": "x"},
                 {"message": "hi", "session_id": "bad id!"}]:
        assert client.post("/ask", json=body).status_code == 422, body
    response = client.post("/ask", content=b"not json", headers={"content-type": "application/json"})
    assert response.status_code == 422
    assert "url" not in str(response.json()), "error body must not contain links"
    assert client.get("/health").status_code == 200, "server stopped answering after bad input"


def check_startup_command_documented(s):
    command = "uvicorn app:app --host 127.0.0.1 --port 8000"
    assert command in s["log"] and command in s["readme"]
    assert s["results"]["server"]["command"] == command


def check_request_log(s):
    calls = s["results"]["server"]["calls"]
    for endpoint in ("/predict-risk", "/triage", "/ask"):
        mine = [c for c in calls if c["endpoint"] == endpoint and c["method"] == "POST"]
        assert len(mine) >= 3, endpoint
        assert sum(c["status"] == 422 for c in mine) >= 1, f"{endpoint} has no rejection"
        assert sum(c["status"] == 200 for c in mine) >= 2, endpoint
        assert all(c["ms"] > 0 for c in mine)
    headings = re.findall(r"^### \d+\. (GET|POST) (\S+): .+$", s["log"], flags=re.MULTILINE)
    assert len(headings) == len(calls)
    for call in calls:
        assert f"Status {call['status']}, {call['ms']:.1f} ms." in s["log"]
    assert s["log"].count("```json") >= 2 * len(calls) - 1, "request/response JSON missing"


def check_timing_table(s):
    timing = s["results"]["timing"]
    assert timing["real_time_calls"] == 100 and timing["batch_orders"] == 4000
    section = s["log"].split("## 3. Batch versus real-time prediction", 1)[1]
    assert "| real-time: predict_one | 100 |" in section and "| batch: predict_batch | 1 | 4,000 |" in section
    assert f"**{timing['real_time_average_ms']:.2f} ms** per call" in section
    assert f"**{timing['batch_total_ms']:.1f} ms** in total" in section
    use_cases = re.findall(r"^\d\. \*\*(Batch|Real-time)\*\*", section, flags=re.MULTILINE)
    assert 3 <= len(use_cases) <= 5 and {"Batch", "Real-time"} <= set(use_cases)


def check_batch_matches_one(s):
    orders = pd.read_csv(ORDERS_CLEAN).sample(n=20, random_state=RANDOM_STATE + 1)
    with tempfile.TemporaryDirectory() as folder:
        input_csv, output_csv = Path(folder) / "in.csv", Path(folder) / "out.csv"
        orders.to_csv(input_csv, index=False)
        scored = predict_batch(input_csv, output_csv)
        reread = pd.read_csv(output_csv)
    single = [predict_one(r) for r in orders.drop(columns=[TARGET]).to_dict("records")]
    assert {"order_id", "refund_probability", "is_risky"} <= set(scored.columns)
    assert max(abs(a - b) for a, b in zip(scored["refund_probability"], single)) <= 1e-9
    assert max(abs(a - b) for a, b in zip(reread["refund_probability"], single)) <= 1e-6
    assert list(reread["is_risky"]) == [p >= RISK_THRESHOLD for p in single]
    assert s["results"]["agreement"]["max_difference_in_memory"] <= 1e-9


def check_readme_headings(s):
    for heading in README_HEADINGS:
        assert f"\n{heading}\n" in s["readme"], heading
    card = readme_section(s["readme"], "## Model card")
    for part in MODEL_CARD_PARTS:
        assert part in card, part


def check_results_match_reports(s):
    block, quoted = part_f_readme.readme_sections()
    assert block.strip() in s["readme"], "README sections differ from what the code writes"
    for item in quoted:
        assert item["text"] in (PROJECT_ROOT / item["report"]).read_text(encoding="utf-8"), item
    table = readme_section(s["readme"], "## Results summary")
    for part in ("| B |", "| C |", "| D |"):
        assert part in table, part
    assert "hit@1 / hit@3" in table and "macro-F1" in table


def check_model_card_limitations(s):
    limitations = readme_section(s["readme"], "## Model card").split("### Known limitations", 1)[1]
    for title, details in REQUIRED_LIMITATIONS:
        line = next((l for l in limitations.splitlines() if title in l), None)
        assert line, title
        for detail in details:
            assert detail in line, (title, detail)
    oversight = readme_section(s["readme"], "## Model card").split("### Human oversight", 1)[1]
    assert "P12" in oversight and "reviewed by a human before any automatic rejection" in oversight


def check_monitoring(s):
    section = readme_section(s["readme"], "## Monitoring and retraining")
    rows = [l for l in section.splitlines() if l.startswith("| ") and not l.startswith("| signal")
            and not l.startswith("| ---")]
    assert len(rows) >= 3 and all(l.rstrip(" |").split(" | ")[-1].strip() for l in rows)
    for signal in ("refund rate", "delivery delay", "ticket category mix"):
        assert signal in section, signal


def check_versioning(s):
    section = readme_section(s["readme"], "## Versioning")
    assert "Git" in section and "DVC" in section and "cannot reproduce" in section


def check_checklist(s):
    section = readme_section(s["readme"], "## Responsible AI checklist")
    for item in CHECKLIST_ITEMS:
        line = next((l for l in section.splitlines() if l.startswith(f"| {item} |")), None)
        assert line, item
        status, reason = line.split(" | ")[1:3]
        assert status in ("met", "not met") and len(reason) > 20, item


def check_no_links(s):
    texts = {"README.md": s["readme"]}
    texts.update({p.relative_to(PROJECT_ROOT).as_posix(): p.read_text(encoding="utf-8")
                  for p in (PROJECT_ROOT / "docs").glob("*.md")})
    for name, text in texts.items():
        assert "://" not in text and "localhost" not in text, f"link in {name}"
    assert "added here as each Part is built" not in s["readme"], "outdated line still in README"


def check_api_log_written_by_code(s):
    assert s["log"] == part_f_reports.api_log(s["results"]), "api_log.md differs from what the code writes"


def check_api_packages_pinned(s):
    pins = dict(line.split("==") for line in
                (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").split() if "==" in line)
    for package in API_PACKAGES:
        assert pins.get(package) == metadata.version(package), (package, pins.get(package))


def check_readme_commands(s):
    commands = ["python -m src.check_part_e", "python -m src.api_log", "python -m src.part_f_reports",
                "python -m src.part_f_readme", "python -m src.check_part_f"]
    positions = [s["readme"].find(command) for command in commands]
    assert all(p >= 0 for p in positions) and positions == sorted(positions), "README order wrong"


CHECKS = [
    ("app.py defines GET /health and POST /predict-risk, /triage, /ask", check_four_endpoints),
    ("models load once at start-up; app.py imports src first", check_models_loaded_at_startup),
    ("/health returns status and model version", check_health),
    ("/predict-risk returns predict_one's probability, RISK_THRESHOLD and flag", check_predict_risk),
    ("/triage classifies; /ask keeps one Memory per session_id", check_triage_and_ask),
    ("invalid payloads rejected with 422 on every POST endpoint; server keeps running",
     check_invalid_payloads),
    ("start-up command documented", check_startup_command_documented),
    ("api_log: >= 3 request/response pairs per POST endpoint, one rejection each, ms timings",
     check_request_log),
    ("api_log: timing table, 100-call average, 4,000-order batch, 3-5 use-case lines",
     check_timing_table),
    ("predict_batch equals predict_one within 1e-9 on 20 orders (CSV within 1e-6)",
     check_batch_matches_one),
    ("README has the five headings and a full model card", check_readme_headings),
    ("README results table matches the reports", check_results_match_reports),
    ("model card lists the required limitations and the P12 oversight rule",
     check_model_card_limitations),
    (">= 3 monitoring signals, each with a trigger", check_monitoring),
    ("Versioning: Git versus DVC and why code alone cannot reproduce a model", check_versioning),
    ("all eight Responsible AI items marked met or not met with evidence", check_checklist),
    ("no links in README or docs; outdated README line removed", check_no_links),
    ("api_log.md is exactly what the code writes", check_api_log_written_by_code),
    ("fastapi, uvicorn, pydantic, httpx pinned at installed versions", check_api_packages_pinned),
    ("every third-party import pinned in requirements.txt", check_requirements_pinned),
    ("README reproduce commands in run order", check_readme_commands),
]


def main():
    state = load_state()
    failures = 0
    try:
        for number, (label, check) in enumerate(CHECKS, start=1):
            try:
                check(state)
                print(f"PASS {number:2d}. {label}")
            except AssertionError as error:
                failures += 1
                print(f"FAIL {number:2d}. {label}: {error}")
    finally:
        state["client"].__exit__(None, None, None)
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} Part F checks passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
