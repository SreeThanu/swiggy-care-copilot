"""Part E: writes docs/agent_report.md.

Run from the repository root (after python -m src.tools and python -m src.agent):
    python -m src.part_e_reports
Every number and every transcript line comes from models/agent_results.json,
which the agent writes from its own run. Sections whose results do not exist
yet are left out.
"""
import json

import pandas as pd

from src.config import AGENT_REPORT, AGENT_RESULTS
from src.reporting import markdown_table


def load_json(path):
    """Return the parsed JSON file, or an empty dict when it does not exist yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def compact(value):
    """A dict or list as one line of JSON for a table cell."""
    return json.dumps(value, ensure_ascii=False).replace("|", "/")


# --------------------------------------------------------------------- tools
def tools_section(agent):
    docs = pd.DataFrame({"what it does and returns": agent["tool_docs"]})
    examples = pd.DataFrame([{"tool": e["tool"], "input": e["input"], "output": compact(e["output"])}
                             for e in agent["tool_examples"]], index=range(1, len(agent["tool_examples"]) + 1))
    return [
        "## 1. Tools",
        "",
        "Four plain functions in `src/tools.py`, each returning a dictionary. An order ID must be "
        "`ORD` followed by exactly six digits; a malformed or unknown ID returns `{\"error\": ...}` "
        "instead of raising.",
        "",
        markdown_table(docs, index_label="tool"),
        "",
        "Recorded calls (`python -m src.tools`):",
        "",
        markdown_table(examples, index_label="#"),
        "",
    ]


# ---------------------------------------------------------------- agent loop
def shown_observation(step):
    """A trace observation for a table cell; policy search results as IDs and scores."""
    observation = step["observation"]
    if step["action"] == "search_policy" and isinstance(observation, dict) and "results" in observation:
        observation = {"results": [f"{r['chunk_id']} {r['score']:.4f}" for r in observation["results"]]}
    return observation


def trace_table(run):
    steps = [{**step, "observation": shown_observation(step)} for step in run["trace"]]
    rows = [{"thought": step["thought"], "action": step["action"],
             "action_input": compact(step["action_input"]) if not isinstance(step["action_input"], str)
             else step["action_input"],
             "observation": compact(step["observation"]) if not isinstance(step["observation"], str)
             else step["observation"]} for step in steps]
    return markdown_table(pd.DataFrame(rows, index=range(1, len(rows) + 1)), index_label="step")


def tools_called_text(run):
    return ", ".join(run["tools_called"]) if run["tools_called"] else "none (no tool called)"


def agent_loop_section(agent):
    rules = pd.DataFrame(agent["rules"]).set_index("id")
    rules["tools (in order)"] = rules["tools"].map(lambda t: ", ".join(t) if t else "none")
    lines = [
        "## 2. Agent loop and rule table",
        "",
        "`run_agent(message, session)` in `src/agent.py` runs four stages:",
        "",
        "1. **Perceive**: an input dictionary with the raw text, any order ID found by the regular "
        "expression `ORD\\d*` (well-formed only if it is ORD plus exactly six digits), the ticket "
        "category and confidence from Part C `classify_ticket`, and the key facts learned this turn.",
        "2. **Reason**: validate first (empty message, malformed order ID), then pick the first "
        "matching rule of the table below and record a one-sentence Thought.",
        "3. **Act**: call that rule's tools.",
        "4. **Observe**: put the tool results in the Context section through Part D "
        "`build_prompt`, with the chunk that should answer first, and call `mock_llm`.",
        "",
        "The rule table is the `RULES` constant in `src/agent.py`; this table is printed from it, "
        "and `src/check_part_e.py` runs a probe message for every rule and asserts the tools "
        "called match. Rules are tried top to bottom; the first match wins.",
        "",
        markdown_table(rules[["name", "when", "tools (in order)", "first_context"]],
                       index_label="rule"),
        "",
        "Notes on the table:",
        "",
        "- The ticket category only matters in R6 (category `late_delivery` counts as being about "
        "lateness) and in the Thought of R8. An order ID in the message always triggers "
        "`get_order_details` and `check_delay_compensation` (R3), whatever the category.",
        "- `predict_refund_risk` runs for every order that exists. Its result goes into the "
        "Context as a `[RISK]` chunk after the compensation result, so it reaches the prompt "
        "but never the customer's answer (mock_llm reads only the first chunk).",
        "- Every prompt also carries the key facts and the two recalled turns as `[MEMORY]` "
        "chunks after the answering chunk, and the buffer view as the conversation history.",
        "- \"Tools called\" is recorded per turn as its own list, separate from the trace, so "
        "an empty list means no tool was called.",
        "",
    ]
    for run in agent["example_runs"]:
        lines += [f"Example trace: \"{run['message']}\" (rule {run['rule']}; tools called: "
                  f"{tools_called_text(run)})", "", trace_table(run), "",
                  f"Answer: {run['answer']}", ""]
    return lines


# ------------------------------------------------------------ invalid inputs
def invalid_inputs_section(agent):
    rows = pd.DataFrame([{"case": r["case"], "message": repr(r["message"]), "rule": r["rule"],
                          "tools called": tools_called_text(r), "answer": r["answer"]}
                         for r in agent["invalid_inputs"]],
                        index=range(1, len(agent["invalid_inputs"]) + 1))
    lines = [
        "## 3. Validation: three refused inputs",
        "",
        "Validation runs before any tool. A malformed order ID or an empty message is refused "
        "with no tool called; a well-formed but unknown ID calls `get_order_details` once, gets "
        "the not-found error, and is refused before any other tool. Each was run in a fresh "
        "session:",
        "",
        markdown_table(rows, index_label="#"),
        "",
    ]
    for run in agent["invalid_inputs"]:
        lines += [f"Trace for the {run['case']} ({repr(run['message'])}):", "", trace_table(run), ""]
    return lines


# -------------------------------------------------------- memory, transcript
def recalled_cell(run):
    return "; ".join(f"turn {r['turn']} ({r['similarity']:.2f})" for r in run["recalled"]) or "none"


def earliest_turn_in_view(run):
    """Turn number of the oldest buffer message still in the view (each turn adds a user
    and an AI message, so buffer message i belongs to turn i // 2 + 1)."""
    view = run["buffer_view"]
    return (view["buffer_turns"] - view["view_turns"]) // 2 + 1 if view["view_turns"] else None


def view_turn_range(run):
    first = earliest_turn_in_view(run)
    return f"{first} to {run['turn'] - 1}" if first else "none"


def memory_section(agent):
    limit = agent["max_context_tokens"]
    return [
        "## 4. Memory",
        "",
        "`Memory` in `src/memory.py` is the session object passed to `run_agent`. It has three "
        "parts:",
        "",
        "- **Conversation buffer**: a list of `{\"role\": \"user\" or \"AI\", \"text\": ...}` "
        "dictionaries holding every turn; nothing is ever deleted from it.",
        "- **Key facts**: a dictionary updated every turn with the name (after \"I am \" or "
        "\"My name is \", starting with a capital letter), the city (after \"from \") and the "
        "last well-formed order ID mentioned. Every read goes through `.get()` with a default, so "
        "a missing fact reads as \"not given\" instead of raising.",
        "- **Vector memory**: every non-empty user turn embedded with `all-MiniLM-L6-v2` (Part C "
        "`src/embeddings.py`) and stored with its turn number; `recall(query, k=2)` returns the "
        "two most similar earlier user turns by `cosine_sim` (Part D). The current turn is stored "
        "after it is answered, so a turn never recalls itself.",
        "",
        f"**Context-window guard:** `MAX_CONTEXT_TOKENS = {limit}`, with tokens approximated as "
        "whitespace-separated words of each turn's text. `history_for_prompt()` walks back from "
        "the newest turn and keeps turns while the total stays within the limit, stopping at the "
        "first turn that does not fit; older turns leave only this view and stay in the buffer, "
        "the vector memory and the key facts. Every prompt holds the key facts and the two "
        "recalled turns as `[MEMORY]` context chunks and the buffer view as the conversation "
        "history.",
        "",
    ]


def transcript_section(agent):
    session, limit = agent["session"], agent["max_context_tokens"]
    rows = pd.DataFrame([{
        "user": r["message"], "answer": r["answer"], "rule": r["rule"],
        "tools called": tools_called_text(r),
        "buffer view tokens": r["buffer_view"]["view_tokens"],
        "messages in view / in buffer": f"{r['buffer_view']['view_turns']} / {r['buffer_view']['buffer_turns']}",
        "turns in view": view_turn_range(r),
        "older turns dropped": "yes" if r["buffer_view"]["dropped"] else "no",
        "recalled turns (similarity)": recalled_cell(r),
        "memory component used": r["memory_source"] or "none",
    } for r in session], index=[r["turn"] for r in session])
    largest = max(r["buffer_view"]["view_tokens"] for r in session)
    first_drop = next((r["turn"] for r in session if r["buffer_view"]["dropped"]), None)
    by_turn = {r["turn"]: r for r in session}
    lines = [
        "## 5. Scripted 12-turn session",
        "",
        "All 12 turns in one session (`python -m src.agent`). \"Buffer view tokens\" is the size "
        "of the buffer view sent in that turn's prompt (the turns before it); \"older turns "
        "dropped\" means the view holds fewer messages than the buffer (each turn adds one user "
        "and one AI message). \"Tools called\" is the "
        "per-turn list of tools, kept apart from the trace.",
        "",
        markdown_table(rows, index_label="turn"),
        "",
        f"- The buffer view peaks at {largest} tokens, "
        + (f"within the {limit}-token limit." if largest <= limit else f"ABOVE the {limit}-token limit.")
        + (f" Older turns are first dropped from the view at turn {first_drop}." if first_drop else ""),
        f"- Key facts at the end of the session: "
        + ", ".join(f"{k} = {v}" for k, v in agent["session_key_facts"].items()) + ".",
        "",
        "Which memory component answered the three memory turns:",
        "",
    ]
    three = by_turn.get(3)
    if three:
        lines.append(
            f"- **Turn 3** (no order ID in the message): rule {three['rule']} took order "
            f"{three['order_id_used']} from the **key facts** (`last_order_id`), called "
            f"{tools_called_text(three)}, and put the compensation result first: "
            f"\"{three['answer']}\"")
    eleven = by_turn.get(11)
    if eleven:
        view = eleven["buffer_view"]
        first = earliest_turn_in_view(eleven)
        gone = (f"so turns 1 to {first - 1}, including turn 1 (name) and turn 2 (order), were no "
                "longer in it" if first and first > 2 else "so the name and order were still in it")
        lines.append(
            f"- **Turn 11**: rule {eleven['rule']} put the **key facts** first. The buffer view held "
            f"only the last {view['view_turns']} of {view['buffer_turns']} messages (turns "
            f"{view_turn_range(eleven)}), {gone}: \"{eleven['answer']}\"")
    twelve = by_turn.get(12)
    if twelve and twelve["recalled"]:
        top = twelve["recalled"][0]
        lines.append(
            f"- **Turn 12**: rule {twelve['rule']} put the top **vector memory** recall first: turn "
            f"{top['turn']}, similarity {top['similarity']:.4f} (\"{top['text']}\"). Answer: "
            f"\"{twelve['answer']}\"")
    lines += ["", "Full trace of each turn:", ""]
    for run in session:
        lines += [f"**Turn {run['turn']}**: \"{run['message']}\"", "", trace_table(run), ""]
    return lines


# ----------------------------------------------------------------- scenarios
def expected_text(expected):
    if "delay_min" in expected:
        text = (f"promised {expected['promised']}, actual {expected['actual']}: delay "
                f"{expected['delay_min']}, INR {expected['compensation_inr']}")
        return text + (f", policy {expected['policy_id']}" if expected.get("policy_id") else "")
    if expected.get("cited"):
        return f"tools {', '.join(expected['tools'])}; cites {expected['cited']}"
    tools = ", ".join(expected["tools"]) if expected["tools"] else "no tool"
    return f"{'only ' if expected['tools'] else ''}{tools}; polite refusal"


def actual_text(scenario):
    actual = scenario["actual"]
    if actual["delay_min"] is not None:
        text = (f"promised {actual['promised']}, actual {actual['actual']}: delay "
                f"{actual['delay_min']}, INR {actual['compensation_inr']}")
        return text + (f", cites {actual['cited']}" if actual["compensation_inr"] else "")
    if actual["refused"]:
        return "refused"
    return f"cites {actual['cited']}" if actual["cited"] else "no citation"


def scenarios_section(agent):
    scenarios = agent["scenarios"]
    rows = pd.DataFrame([{
        "message": s["run"]["message"], "tools called": tools_called_text(s["run"]),
        "compensation (INR)": s["actual"]["compensation_inr"] if s["actual"]["compensation_inr"] is not None else "n/a",
        "expected": expected_text(s["expected"]), "result": actual_text(s),
        "matches": "yes" if s["match"] else "NO",
    } for s in scenarios], index=[s["number"] for s in scenarios])
    answers = pd.DataFrame({"answer": [s["run"]["answer"] for s in scenarios]},
                           index=[s["number"] for s in scenarios])
    matched = sum(s["match"] for s in scenarios)
    return [
        "## 6. Scenario evaluation",
        "",
        "Each scenario runs in a fresh session. The promised and actual minutes in the brief's "
        "message column are treated as expected values and checked against `get_order_details`. "
        "A scenario matches only if every expected value matches and, for compensation "
        "scenarios, the answer itself states the delay and the INR amount.",
        "",
        markdown_table(rows, index_label="#"),
        "",
        f"**{matched} of {len(scenarios)} scenarios match the expected values**. "
        + "Boundary cases: " + "; ".join(f"delay {b['actual']['delay_min']} minutes gives INR "
                    f"{b['actual']['compensation_inr']} ({'as expected' if b['match'] else 'NOT as expected'})"
                    for b in scenarios if b["expected"].get("delay_min") in (29, 30)) + ".",
        "",
        markdown_table(answers, index_label="#"),
        "",
    ]


# ------------------------------------------------------- single or several
def single_agent_section(agent):
    tool_count = len(agent["tool_docs"])
    rule_count = len(agent["rules"])
    return [
        "## 7. Single agent or several",
        "",
        f"1. One agent is enough here: {tool_count} cheap, deterministic tools, {rule_count} rules in "
        "its table, and one customer conversation at a time.",
        "2. Every rule needs the same shared state (key facts, buffer, recalled turns), and one "
        "loop keeps that state in one place with one trace that is easy to audit.",
        "3. Splitting would add hand-offs that can lose context (turn 3 only works because the "
        "remembered order is next to the compensation tool) without adding any ability.",
        "4. I would split it if the work grew: a real LLM with long reasoning per step, many more "
        "tools, actions with side effects such as issuing refunds, or a separate approval step.",
        "5. Then: a **Triage agent** (classify_ticket, validation, memory) hands the category, "
        "the validated order ID and the key facts to a specialist.",
        "6. An **Order agent** (get_order_details, check_delay_compensation, predict_refund_risk) "
        "returns the delay, the INR amount, the policy ID and the risk flag.",
        "7. A **Policy agent** (search_policy, MIN_SCORE check) returns the cited policy chunk or "
        "\"insufficient\".",
        "8. A **Response agent** builds the prompt from those results plus the buffer view and "
        "writes the answer; a human approves any credit above a limit before it is issued.",
        "",
    ]


# ---------------------------------------------------------------------- main
def agent_report(agent):
    lines = ["# Agent report (Part E)", "",
             "Written by `python -m src.part_e_reports` from the output of `python -m src.tools` "
             "and `python -m src.agent`.", ""]
    if "tool_examples" in agent:
        lines += tools_section(agent)
    if "rules" in agent and "example_runs" in agent:
        lines += agent_loop_section(agent)
    if "session" in agent:
        lines += memory_section(agent) + transcript_section(agent)
    if "invalid_inputs" in agent:
        lines += invalid_inputs_section(agent)
    if "scenarios" in agent:
        lines += scenarios_section(agent)
    if "rules" in agent and "tool_docs" in agent:
        lines += single_agent_section(agent)
    return "\n".join(lines).rstrip() + "\n"


def main():
    AGENT_REPORT.write_text(agent_report(load_json(AGENT_RESULTS)), encoding="utf-8")
    print(f"wrote {AGENT_REPORT.name}")


if __name__ == "__main__":
    main()
