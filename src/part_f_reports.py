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


# ------------------------------------------------------ batch versus one
def timing_section(api):
    timing, agreement = api["timing"], api["agreement"]
    table = pd.DataFrame({
        "real-time: predict_one": {"calls": timing["real_time_calls"],
                                   "orders scored": timing["real_time_calls"],
                                   "total time (ms)": timing["real_time_total_ms"],
                                   "time per order (ms)": timing["real_time_average_ms"]},
        "batch: predict_batch": {"calls": 1, "orders scored": timing["batch_orders"],
                                 "total time (ms)": timing["batch_total_ms"],
                                 "time per order (ms)": timing["batch_per_order_ms"]},
    }).T
    speedup = timing["real_time_average_ms"] / timing["batch_per_order_ms"]
    batch_all_ms = timing["real_time_average_ms"] * timing["batch_orders"]
    return [
        "## 3. Batch versus real-time prediction",
        "",
        "`predict_one(order_dict)` scores one cleaned order immediately; "
        "`predict_batch(input_csv, output_csv)` scores a whole file, writes `order_id`, "
        "`refund_probability` and `is_risky` to the output CSV and returns the same DataFrame. Both "
        "go through the same `score_orders` code path in `src/predict.py`. Both were timed in one "
        "process after a warm-up call that loads model v2:",
        "",
        markdown_table(table, index_label="mode", decimals=4),
        "",
        f"- Average of {timing['real_time_calls']} `predict_one` calls: "
        f"**{timing['real_time_average_ms']:.2f} ms** per call.",
        f"- One `predict_batch` call over all {timing['batch_orders']:,} orders: "
        f"**{timing['batch_total_ms']:.1f} ms** in total ({timing['batch_flagged']:,} orders at or "
        f"above RISK_THRESHOLD {timing['risk_threshold']}, written to "
        "`data/processed/orders_risk_scores.csv`).",
        f"- Per order, batch is about {speedup:,.0f} times faster: scoring all "
        f"{timing['batch_orders']:,} orders one call at a time would take about "
        f"{batch_all_ms / 1000:.1f} s instead of {timing['batch_total_ms'] / 1000:.2f} s, because "
        "the per-call overhead (building a one-row DataFrame, features, segment lookup) is paid "
        "once per batch instead of once per order.",
        f"- Agreement: on {agreement['orders']} sampled orders the probabilities `predict_batch` "
        f"returns in memory differ from `predict_one` by at most "
        f"{agreement['max_difference_in_memory']:.1e} (required: within 1e-9); after writing and "
        f"re-reading the CSV, by at most {agreement['max_difference_csv']:.1e} (required: 1e-6).",
        "",
        "Which care use case suits each mode:",
        "",
        "1. **Batch** for the nightly list of risky orders: the care team reviews every order "
        "at or above the threshold before the next day, latency does not matter, and one pass "
        "over the whole table is far cheaper per order.",
        "2. **Batch** for monitoring and retraining checks, which compare whole days of scores and "
        "refund rates rather than single orders.",
        "3. **Real-time** for a live chat (`/ask` and `/predict-risk`): one customer is waiting, "
        f"so one order must be scored at once, and {timing['real_time_average_ms']:.0f} ms per "
        "order is well inside a chat reply.",
        "4. **Real-time** when an agent opens a ticket, so the risk flag reflects the order as it "
        "is now rather than as of last night's batch.",
        "",
    ]


# ---------------------------------------------------------------------- main
def api_log(api):
    lines = []
    if "server" in api:
        lines += request_log_section(api)
    if "timing" in api and "agreement" in api:
        lines += timing_section(api)
    return "\n".join(lines).rstrip() + "\n"


def main():
    API_LOG.write_text(api_log(load_json(API_RESULTS)), encoding="utf-8")
    print(f"wrote {API_LOG.name}")


if __name__ == "__main__":
    main()
