"""Part F: writes docs/api_log.md.

Run from the repository root (after python -m src.api_log):
    python -m src.part_f_reports
Every request, response and timing comes from models/api_results.json,
which src.api_log writes from a real run of the server. Sections whose
results do not exist yet are left out.
"""
import json

import pandas as pd

from src.config import API_LOG, API_RESULTS
from src.reporting import markdown_table


def load_json(path):
    """Return the parsed JSON file, or an empty dict when it does not exist yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pretty(value):
    return json.dumps(value, indent=2, ensure_ascii=False)


# ----------------------------------------------------------------- requests
def request_log_section(api):
    server = api["server"]
    calls = server["calls"]
    summary = pd.DataFrame([{"endpoint": f"{c['method']} {c['endpoint']}", "purpose": c["purpose"],
                             "status": c["status"], "time (ms)": c["ms"]} for c in calls],
                           index=range(1, len(calls) + 1))
    post_calls = [c for c in calls if c["method"] == "POST"]
    per_endpoint = pd.DataFrame([
        {"endpoint": endpoint,
         "requests": sum(c["endpoint"] == endpoint for c in post_calls),
         "rejected (422)": sum(c["endpoint"] == endpoint and c["status"] == 422 for c in post_calls)}
        for endpoint in dict.fromkeys(c["endpoint"] for c in post_calls)]).set_index("endpoint")
    lines = [
        "# API log (Part F)",
        "",
        "Written by `python -m src.part_f_reports` from the output of `python -m src.api_log`, "
        "which starts the server as a subprocess, sends real HTTP requests with httpx, records "
        "each round-trip time on the client, and stops the server.",
        "",
        "## 1. Starting the server",
        "",
        "Exact command, run from the repository root (the API listens on 127.0.0.1 only):",
        "",
        "```bash",
        server["command"],
        "```",
        "",
        f"The models load once at start-up; in this run the server answered its first health "
        f"check {server['start_seconds']:.1f} seconds after the command was started. "
        + (f"It was stopped with SIGTERM afterwards (exit code {server['server_exit_code']}, "
           "the normal result of that signal). " if server["server_exit_code"] == -15 else
           f"It exited with code {server['server_exit_code']} when stopped. ")
        + "Timings are from one run on "
        "the author's laptop and change slightly from run to run.",
        "",
        "## 2. Requests and responses",
        "",
        markdown_table(summary, index_label="#", decimals=1),
        "",
        markdown_table(per_endpoint, index_label="POST endpoint"),
        "",
        "A rejected request gets HTTP 422 with a JSON body naming each invalid field; it never "
        "reaches the models and the server keeps running.",
        "",
    ]
    for number, call in enumerate(calls, start=1):
        lines += [f"### {number}. {call['method']} {call['endpoint']}: {call['purpose']}", "",
                  f"Status {call['status']}, {call['ms']:.1f} ms.", ""]
        if call["request"] is not None:
            lines += ["Request:", "", "```json", pretty(call["request"]), "```", ""]
        lines += ["Response:", "", "```json", pretty(call["response"]), "```", ""]
    return lines


# ---------------------------------------------------------------------- main
def api_log(api):
    lines = []
    if "server" in api:
        lines += request_log_section(api)
    return "\n".join(lines).rstrip() + "\n"


def main():
    API_LOG.write_text(api_log(load_json(API_RESULTS)), encoding="utf-8")
    print(f"wrote {API_LOG.name}")


if __name__ == "__main__":
    main()
