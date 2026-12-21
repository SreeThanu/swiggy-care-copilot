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


# ---------------------------------------------------------------------- main
def agent_report(agent):
    lines = ["# Agent report (Part E)", "",
             "Written by `python -m src.part_e_reports` from the output of `python -m src.tools` "
             "and `python -m src.agent`.", ""]
    if "tool_examples" in agent:
        lines += tools_section(agent)
    if "rules" in agent and "example_runs" in agent:
        lines += agent_loop_section(agent)
    if "invalid_inputs" in agent:
        lines += invalid_inputs_section(agent)
    return "\n".join(lines).rstrip() + "\n"


def main():
    AGENT_REPORT.write_text(agent_report(load_json(AGENT_RESULTS)), encoding="utf-8")
    print(f"wrote {AGENT_REPORT.name}")


if __name__ == "__main__":
    main()
