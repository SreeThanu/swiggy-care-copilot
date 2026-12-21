"""Part F: record real API calls and time batch versus real-time prediction.

Run from the repository root:
    python -m src.api_log
It starts the API with SERVER_COMMAND as a subprocess on 127.0.0.1, sends
real HTTP requests with httpx (valid and invalid ones), records every
request, response and round-trip time in milliseconds, stops the server, and
then times predict_one and predict_batch. Everything goes to
models/api_results.json; python -m src.part_f_reports writes docs/api_log.md.
"""
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pandas as pd

from src.config import (
    API_HOST, API_PORT, API_RESULTS, BATCH_SCORES, ORDERS_CLEAN, PROJECT_ROOT, RANDOM_STATE, TARGET,
)
from src.predict import RISK_THRESHOLD, predict_batch, predict_one

SERVER_COMMAND = ["uvicorn", "app:app", "--host", API_HOST, "--port", str(API_PORT)]
START_TIMEOUT_SECONDS = 180
REAL_TIME_CALLS = 100
AGREEMENT_ORDERS = 20


def order_record(order_id):
    """One cleaned order as the JSON body /predict-risk expects."""
    orders = pd.read_csv(ORDERS_CLEAN)
    row = orders.loc[orders["order_id"] == order_id].drop(columns=[TARGET]).iloc[0]
    return json.loads(row.to_json())


def api_requests():
    """The requests to send, in order: (endpoint, method, body, what it shows)."""
    valid_order = order_record("ORD000266")
    second_order = order_record("ORD000002")
    invalid_order = {key: value for key, value in valid_order.items() if key != "customer_id"}
    invalid_order["items_count"] = "three"
    return [
        ("/health", "GET", None, "health check"),
        ("/predict-risk", "POST", valid_order, "valid order (104 minutes late)"),
        ("/predict-risk", "POST", second_order, "valid order (8 minutes late)"),
        ("/predict-risk", "POST", invalid_order,
         "invalid: customer_id missing and items_count is text"),
        ("/triage", "POST", {"text": "my order has not arrived and it is late"}, "valid ticket"),
        ("/triage", "POST", {"text": "money was debited but the payment failed"}, "valid ticket"),
        ("/triage", "POST", {"text": "   "}, "invalid: blank text"),
        ("/ask", "POST", {"message": "My order ORD000266 was very late.", "session_id": "log-1"},
         "valid, session log-1 turn 1"),
        ("/ask", "POST", {"message": "Will I get any compensation for it?", "session_id": "log-1"},
         "valid, session log-1 turn 2: no order ID, uses the remembered order"),
        ("/ask", "POST", {"message": "How long does a card refund take?", "session_id": "log-2"},
         "valid, new session log-2"),
        ("/ask", "POST", {"message": "Where is my order?"}, "invalid: session_id missing"),
    ]


def server_executable():
    """The uvicorn script of this Python environment (found next to the
    interpreter, so the command works without activating the environment)."""
    local = Path(sys.executable).parent / "uvicorn"
    return str(local) if local.exists() else shutil.which("uvicorn")


def wait_until_up(client, process):
    """Poll /health until the server answers; fail if it exits or times out."""
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited early with code {process.returncode}")
        try:
            if client.get("/health").status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not start in time")


def record_requests():
    """Start the server, send every request, stop the server; returns the log."""
    with httpx.Client(base_url=f"http://{API_HOST}:{API_PORT}", timeout=120) as probe:
        try:
            probe.get("/health")
            raise RuntimeError(f"port {API_PORT} is already in use; stop that server first")
        except httpx.TransportError:
            pass
    server_log = tempfile.TemporaryFile()
    started = time.perf_counter()
    process = subprocess.Popen([server_executable(), *SERVER_COMMAND[1:]], cwd=PROJECT_ROOT,
                               stdout=server_log, stderr=subprocess.STDOUT)
    log = []
    try:
        with httpx.Client(base_url=f"http://{API_HOST}:{API_PORT}", timeout=120) as client:
            wait_until_up(client, process)
            start_seconds = time.perf_counter() - started
            for endpoint, method, body, purpose in api_requests():
                begin = time.perf_counter()
                response = client.request(method, endpoint, json=body)
                elapsed_ms = (time.perf_counter() - begin) * 1000
                log.append({"endpoint": endpoint, "method": method, "purpose": purpose,
                            "request": body, "status": response.status_code,
                            "response": response.json(), "ms": elapsed_ms})
    finally:
        process.terminate()
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        server_log.close()
    return {"command": " ".join(SERVER_COMMAND), "start_seconds": start_seconds,
            "server_exit_code": process.returncode, "calls": log}


def time_prediction_modes():
    """Average of REAL_TIME_CALLS predict_one calls and one predict_batch call
    over every cleaned order, both after a warm-up call that loads the model."""
    orders = pd.read_csv(ORDERS_CLEAN)
    records = orders.drop(columns=[TARGET]).head(REAL_TIME_CALLS).to_dict("records")
    predict_one(records[0])
    begin = time.perf_counter()
    for record in records:
        predict_one(record)
    one_total = time.perf_counter() - begin
    begin = time.perf_counter()
    scored = predict_batch(ORDERS_CLEAN, BATCH_SCORES)
    batch_total = time.perf_counter() - begin
    return {"real_time_calls": len(records), "real_time_total_ms": one_total * 1000,
            "real_time_average_ms": one_total * 1000 / len(records),
            "batch_orders": len(scored), "batch_total_ms": batch_total * 1000,
            "batch_per_order_ms": batch_total * 1000 / len(scored),
            "batch_flagged": int(scored["is_risky"].sum()), "risk_threshold": RISK_THRESHOLD}


def batch_versus_one(count=AGREEMENT_ORDERS):
    """Largest difference between predict_batch's in-memory probabilities and
    predict_one on `count` sampled orders, and after the CSV is re-read."""
    orders = pd.read_csv(ORDERS_CLEAN).sample(n=count, random_state=RANDOM_STATE)
    with tempfile.TemporaryDirectory() as folder:
        input_csv, output_csv = Path(folder) / "in.csv", Path(folder) / "out.csv"
        orders.to_csv(input_csv, index=False)
        in_memory = predict_batch(input_csv, output_csv)["refund_probability"].to_numpy()
        reread = pd.read_csv(output_csv)["refund_probability"].to_numpy()
    single = [predict_one(record) for record in orders.drop(columns=[TARGET]).to_dict("records")]
    return {"orders": count, "order_ids": orders["order_id"].tolist(),
            "max_difference_in_memory": float(max(abs(a - b) for a, b in zip(in_memory, single))),
            "max_difference_csv": float(max(abs(a - b) for a, b in zip(reread, single)))}


def main():
    results = {"server": record_requests()}
    print(f"server started in {results['server']['start_seconds']:.1f} s")
    for call in results["server"]["calls"]:
        print(f"{call['method']} {call['endpoint']} -> {call['status']} in {call['ms']:.1f} ms")
    results["timing"] = time_prediction_modes()
    results["agreement"] = batch_versus_one()
    print(results["timing"], results["agreement"]["max_difference_in_memory"])
    API_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
