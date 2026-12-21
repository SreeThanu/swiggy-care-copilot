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


# ---------------------------------------------------------------------- main
def agent_report(agent):
    lines = ["# Agent report (Part E)", "",
             "Written by `python -m src.part_e_reports` from the output of `python -m src.tools` "
             "and `python -m src.agent`.", ""]
    if "tool_examples" in agent:
        lines += tools_section(agent)
    return "\n".join(lines).rstrip() + "\n"


def main():
    AGENT_REPORT.write_text(agent_report(load_json(AGENT_RESULTS)), encoding="utf-8")
    print(f"wrote {AGENT_REPORT.name}")


if __name__ == "__main__":
    main()
