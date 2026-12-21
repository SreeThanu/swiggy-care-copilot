"""Part E acceptance checks: every criterion in the brief as an assertion.

Run from the repository root (after the Part E commands in README):
    python -m src.check_part_e
Prints PASS or FAIL for each check and exits with status 1 if any fail.
The expected scenario values are written here from the brief, independently
of the SCENARIOS constant in src/agent.py.
"""
import inspect

from src import part_e_reports, tools
from src.agent import RULES, RULES_BY_ID, SCRIPTED_SESSION, run_agent
from src.check_part_b import check_requirements_pinned
from src.config import AGENT_REPORT, AGENT_RESULTS, PROJECT_ROOT
from src.memory import MAX_CONTEXT_TOKENS, Memory, count_tokens

TRACE_KEYS = {"thought", "action", "action_input", "observation"}
TOOL_RETURN_KEYS = {
    "get_order_details": {"order_id", "city", "payment_mode", "promised_eta_min",
                          "actual_delivery_min", "delay_min", "order_value_inr", "membership_level"},
    "check_delay_compensation": {"order_id", "delay_min", "compensation_inr", "policy_id"},
    "predict_refund_risk": {"order_id", "risk_probability", "at_or_above_threshold"},
}
# From the brief's scenario table: message -> (delay, INR) or tools / citation.
EXPECTED_COMPENSATION = {
    "ORD000266 was delivered so late, what do I get?": (104, 100),
    "Order ORD000047 arrived late": (58, 50),
    "ORD000009 reached after a long wait": (30, 50),
    "ORD000001 was a bit late": (29, 0),
    "ORD000002 was fine, just checking the status": (8, 0),
}
# One probe per rule: (session setup messages, probe message, expected rule).
RULE_PROBES = [
    ([], "   ", "R1"),
    ([], "Where is ORD00026?", "R2"),
    ([], "My order ORD000047 is late", "R3"),
    (["My order ORD000047 is late"], "Remind me which order I complained about", "R4"),
    (["How do I change my registered mobile number?"], "What did I ask earlier?", "R5"),
    (["My order ORD000047 is late"], "Will I get any compensation?", "R6"),
    ([], "Hi, I am Meera from Delhi.", "R7"),
    ([], "Can I use two promo codes on one order?", "R8"),
]


def load_state():
    session = Memory()
    live = [run_agent(message, session) for message in SCRIPTED_SESSION]
    return {"results": part_e_reports.load_json(AGENT_RESULTS),
            "report": AGENT_REPORT.read_text(encoding="utf-8"), "live_session": live,
            "turns": {run["turn"]: run for run in live}}


def answer_tag(answer):
    return answer.rsplit("[", 1)[-1].rstrip("]") if answer.endswith("]") else None


# --------------------------------------------------------------- the checks
def check_tools_exist(s):
    for name in ("get_order_details", "check_delay_compensation", "predict_refund_risk", "search_policy"):
        function = getattr(tools, name)
        assert callable(function) and inspect.getdoc(function), f"{name} missing or undocumented"
    for name, keys in TOOL_RETURN_KEYS.items():
        output = getattr(tools, name)("ORD000266")
        assert keys <= set(output), (name, keys - set(output))
    found = tools.search_policy("How long does a card refund take?")
    assert len(found["results"]) == 3 and {"chunk_id", "text", "score"} <= set(found["results"][0])


def check_tool_errors(s):
    for name in ("get_order_details", "check_delay_compensation", "predict_refund_risk"):
        for bad in ("ORD00026", "ORD999999", "ord000266", "ORD0002666", "", None, 266):
            output = getattr(tools, name)(bad)
            assert isinstance(output, dict) and "error" in output, (name, bad, output)


def check_p01_rule(s):
    for delay, amount in [(-5, 0), (0, 0), (29, 0), (30, 50), (59, 50), (60, 100), (300, 100)]:
        assert tools.compensation_for_delay(delay) == amount, (delay, amount)


def check_trace_shape(s):
    runs = s["live_session"] + [run_agent(m) for m in ("", "Where is ORD00026?", "ORD999999 never reached me")]
    for run in runs:
        assert isinstance(run["answer"], str) and run["answer"], run["message"]
        assert run["trace"] and all(set(step) == TRACE_KEYS for step in run["trace"]), run["message"]
        assert [step["action"] for step in run["trace"] if step["action"] in tools.TOOLS] == run["tools_called"]


def check_rule_table_matches_code(s):
    assert [rule["id"] for rule in RULES] == [f"R{n}" for n in range(1, 9)]
    for setup, probe, expected_rule in RULE_PROBES:
        session = Memory()
        for message in setup:
            run_agent(message, session)
        run = run_agent(probe, session)
        assert run["rule"] == expected_rule, (probe, run["rule"], expected_rule)
        assert run["tools_called"] == RULES_BY_ID[expected_rule]["tools"], (probe, run["tools_called"])
    for rule in RULES:
        assert f"| {rule['id']} | {rule['name']} |" in s["report"], f"{rule['id']} not in report"


def check_order_id_overrides_category(s):
    run = run_agent("ORD000266 was delivered so late, what do I get?")
    assert run["perceived"]["category"] != "late_delivery", "probe no longer tests the override"
    assert run["tools_called"][:2] == ["get_order_details", "check_delay_compensation"]


def check_invalid_inputs(s):
    malformed = run_agent("Where is ORD00026?")
    empty = run_agent("   ")
    unknown = run_agent("ORD999999 never reached me")
    assert malformed["tools_called"] == [] and "not a valid order ID" in malformed["answer"]
    assert empty["tools_called"] == [] and "Sorry" in empty["answer"]
    assert unknown["tools_called"] == ["get_order_details"] and "could not find" in unknown["answer"]
    for case in ("malformed order ID", "empty message", "unknown well-formed order ID"):
        assert f"| {case} |" in s["report"], case


def check_transcript_complete(s):
    stored = s["results"]["session"]
    assert len(stored) == 12 and [r["message"] for r in stored] == SCRIPTED_SESSION
    assert [r["answer"] for r in stored] == [r["answer"] for r in s["live_session"]], "stale transcript"
    assert [r["tools_called"] for r in stored] == [r["tools_called"] for r in s["live_session"]]
    for turn in range(1, 13):
        assert f"\n| {turn} | {SCRIPTED_SESSION[turn - 1]} |" in s["report"], f"turn {turn} missing"


def check_buffer_view_limit(s):
    assert MAX_CONTEXT_TOKENS == 150
    for run in s["live_session"]:
        assert run["buffer_view"]["view_tokens"] <= 150, run["turn"]
    memory = Memory()
    for number in range(40):
        memory.add_turn("user", " ".join(["word"] * (7 + number % 30)))
    view = memory.history_for_prompt()
    assert sum(count_tokens(t["text"]) for t in view) <= 150 and view == memory.buffer[-len(view):]
    assert len(memory.buffer) == 40, "the buffer itself must keep every turn"


def check_dropped_by_turn_11(s):
    eleven = s["turns"][11]["buffer_view"]
    assert eleven["dropped"] and eleven["view_turns"] < eleven["buffer_turns"]
    assert "| 11 | Remind me" in s["report"] and "| yes |" in s["report"].split("| 11 | Remind me")[1].split("\n")[0]


def check_key_facts_get(s):
    memory = Memory()
    assert memory.fact("name") == "not given" and memory.fact("city", None) is None
    assert ".get(" in inspect.getsource(Memory.fact)
    assert s["results"]["session_key_facts"] == {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}


def check_turn_3(s):
    three = s["turns"][3]
    assert "ORD" not in three["message"]
    assert "ORD000266" in three["answer"] and "104 minutes" in three["answer"] and "INR 100" in three["answer"]
    assert three["memory_source"] == "key facts (last_order_id)" and answer_tag(three["answer"]) == "P01"
    assert "**Turn 3**" in s["report"] and "from the **key facts**" in s["report"]


def check_turn_11(s):
    eleven = s["turns"][11]
    assert "ORD000266" in eleven["answer"] and "Aarav" in eleven["answer"]
    assert eleven["tools_called"] == [] and answer_tag(eleven["answer"]) == "MEMORY"
    assert eleven["memory_source"] == "key facts" and "**Turn 11**: rule R4 put the **key facts** first" in s["report"]


def check_turn_12(s):
    twelve = s["turns"][12]
    assert twelve["recalled"][0]["turn"] == 6, twelve["recalled"]
    assert "registered mobile number" in twelve["answer"] and "turn 6" in twelve["answer"]
    assert twelve["memory_source"] == "vector memory" and answer_tag(twelve["answer"]) == "MEMORY"
    similarity = f"{twelve['recalled'][0]['similarity']:.4f}"
    assert f"turn 6, similarity {similarity}" in s["report"]


def check_policy_turns(s):
    expected = {4: "P02", 5: "P08", 6: "P09", 7: "P11", 8: "P10", 9: "P07", 10: "P06"}
    for turn, policy in expected.items():
        run = s["turns"][turn]
        top = next(step for step in run["trace"] if step["action"] == "search_policy")
        assert top["observation"]["results"][0]["policy_id"] == policy, (turn, policy)
        assert answer_tag(run["answer"]) == policy, (turn, run["answer"])


def check_scenarios(s):
    for message, (delay, amount) in EXPECTED_COMPENSATION.items():
        run = run_agent(message)
        result = next(step["observation"] for step in run["trace"]
                      if step["action"] == "check_delay_compensation")
        assert (result["delay_min"], result["compensation_inr"]) == (delay, amount), message
        assert f"{delay} minutes" in run["answer"] and f"INR {amount}" in run["answer"]
        if amount:
            assert result["policy_id"] == "P01" and answer_tag(run["answer"]) == "P01"
    assert run_agent("ORD999999 never reached me")["tools_called"] == ["get_order_details"]
    assert run_agent("Where is ORD00026?")["tools_called"] == []
    card = run_agent("How long does a card refund take?")
    assert card["tools_called"] == ["search_policy"] and answer_tag(card["answer"]) == "P02"
    stored = s["results"]["scenarios"]
    assert len(stored) == 8 and all(sc["match"] for sc in stored)
    assert "**8 of 8 scenarios match the expected values**" in s["report"]


def check_single_agent_section(s):
    section = s["report"].split("## 7. Single agent or several", 1)[1].strip().splitlines()
    numbered = [line for line in section if line[:2].rstrip(".").isdigit()]
    assert 6 <= len(numbered) <= 10, len(numbered)


def check_report_written_by_code(s):
    assert s["report"] == part_e_reports.agent_report(s["results"]), \
        "agent_report.md differs from what the code writes"


def check_readme_commands(s):
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    commands = ["python -m src.check_part_d", "python -m src.tools", "python -m src.agent",
                "python -m src.part_e_reports", "python -m src.check_part_e"]
    positions = [readme.find(command) for command in commands]
    assert all(p >= 0 for p in positions) and positions == sorted(positions), "README order wrong"


CHECKS = [
    ("four tools exist with docstrings and the stated return keys", check_tools_exist),
    ("malformed and missing IDs return an error key instead of raising", check_tool_errors),
    ("P01 applied exactly at the 30 and 60 minute boundaries", check_p01_rule),
    ("run_agent returns an answer and a thought/action/action_input/observation trace",
     check_trace_shape),
    ("rule table documented and matches code (one probe per rule)", check_rule_table_matches_code),
    ("order ID triggers order tools regardless of class", check_order_id_overrides_category),
    ("malformed ID and empty message: no tool; unknown ID: only get_order_details; in report",
     check_invalid_inputs),
    ("transcript covers all 12 turns and matches a fresh run", check_transcript_complete),
    ("buffer view never exceeds 150 approximated tokens; buffer keeps every turn",
     check_buffer_view_limit),
    ("older turns dropped from the buffer view by turn 11", check_dropped_by_turn_11),
    ("key facts read with .get and a default; session facts correct", check_key_facts_get),
    ("turn 3: ORD000266, 104 minutes, INR 100 from remembered order (key facts)", check_turn_3),
    ("turn 11: names ORD000266 and Aarav from key facts", check_turn_11),
    ("turn 12: recalls turn 6 (registered mobile number) from vector memory, with similarity",
     check_turn_12),
    ("policy turns 4 to 10 retrieve and cite P02, P08, P09, P11, P10, P07, P06", check_policy_turns),
    ("scenarios: delays 104/58/30/29/8, INR 100/50/50/0/0, tools for 6 and 7, P02 for 8",
     check_scenarios),
    ("single agent or several: 6 to 10 lines", check_single_agent_section),
    ("agent_report.md is exactly what the code writes", check_report_written_by_code),
    ("every third-party import pinned in requirements.txt", check_requirements_pinned),
    ("README reproduce commands in run order", check_readme_commands),
]


def main():
    state = load_state()
    failures = 0
    for number, (label, check) in enumerate(CHECKS, start=1):
        try:
            check(state)
            print(f"PASS {number:2d}. {label}")
        except AssertionError as error:
            failures += 1
            print(f"FAIL {number:2d}. {label}: {error}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} Part E checks passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
