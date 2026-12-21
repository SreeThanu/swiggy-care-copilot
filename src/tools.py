"""Part E: the four tools the care agent can call.

Each tool is a plain function that returns a dictionary. A malformed or
unknown order ID gives {"error": ...} instead of raising, so the agent can
refuse politely.

Run from the repository root to record one example call of every tool:
    python -m src.tools
"""
import json
import re
from functools import lru_cache

import pandas as pd

from src.config import AGENT_RESULTS, ORDERS_CLEAN, TARGET
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")
COMPENSATION_POLICY = "P01"
# Policy P01: (minimum delay in minutes, wallet credit in INR), largest first.
COMPENSATION_TIERS = [(60, 100), (30, 50)]


@lru_cache(maxsize=1)
def load_orders():
    """The cleaned orders table, indexed by order_id (read once)."""
    return pd.read_csv(ORDERS_CLEAN).set_index("order_id", drop=False)


def order_id_error(order_id):
    """The error message for a malformed or unknown order ID, or None."""
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.match(order_id):
        return (f"malformed order ID {order_id!r}: an order ID is ORD followed by "
                "exactly six digits, for example ORD000123")
    if order_id not in load_orders().index:
        return f"order {order_id} not found"
    return None


def get_order_details(order_id):
    """Look an order up in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min,
    actual_delivery_min, delay_min (actual minus promised minutes),
    order_value_inr and membership_level; or {"error": ...} when the ID is
    malformed (not ORD plus exactly six digits) or not found."""
    error = order_id_error(order_id)
    if error:
        return {"error": error, "order_id": order_id}
    order = load_orders().loc[order_id]
    return {
        "order_id": order_id,
        "city": str(order["city"]),
        "payment_mode": str(order["payment_mode"]),
        "promised_eta_min": int(order["promised_eta_min"]),
        "actual_delivery_min": int(order["actual_delivery_min"]),
        "delay_min": int(order["actual_delivery_min"] - order["promised_eta_min"]),
        "order_value_inr": float(order["order_value_inr"]),
        "membership_level": str(order["membership_level"]),
    }


def compensation_for_delay(delay_min):
    """INR wallet credit that policy P01 gives for a delay in minutes."""
    return next((amount for minimum, amount in COMPENSATION_TIERS if delay_min >= minimum), 0)


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: a delay of 60 minutes or more earns INR 100,
    30 minutes or more INR 50, otherwise INR 0.

    Returns order_id, delay_min, compensation_inr and policy_id ("P01"),
    plus promised_eta_min and actual_delivery_min; or {"error": ...}."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    return {"order_id": order_id, "delay_min": details["delay_min"],
            "compensation_inr": compensation_for_delay(details["delay_min"]),
            "policy_id": COMPENSATION_POLICY,
            "promised_eta_min": details["promised_eta_min"],
            "actual_delivery_min": details["actual_delivery_min"]}


def predict_refund_risk(order_id):
    """Refund-risk probability of an order from models/model_v2.pkl.

    Builds the order's features with the Part A build_features (inside
    predict_one) and returns order_id, risk_probability, threshold,
    at_or_above_threshold and model_version; or {"error": ...}."""
    error = order_id_error(order_id)
    if error:
        return {"error": error, "order_id": order_id}
    order = load_orders().loc[order_id].drop(labels=[TARGET]).to_dict()
    probability = predict_one(order, version=DEFAULT_VERSION)
    return {"order_id": order_id, "risk_probability": probability,
            "threshold": RISK_THRESHOLD, "at_or_above_threshold": probability >= RISK_THRESHOLD,
            "model_version": DEFAULT_VERSION}


def search_policy(query):
    """Retrieve the top 3 policy sections for a query (Part D retrieve).

    Returns the query and a list of results, each with chunk_id, policy_id,
    text and cosine score, highest score first."""
    results = retrieve(query, k=3)
    return {"query": query,
            "results": [{key: r[key] for key in ("chunk_id", "policy_id", "text", "score")}
                        for r in results]}


TOOLS = {"get_order_details": get_order_details,
         "check_delay_compensation": check_delay_compensation,
         "predict_refund_risk": predict_refund_risk,
         "search_policy": search_policy}

EXAMPLE_CALLS = [
    ("get_order_details", "ORD000266"),
    ("get_order_details", "ORD00026"),
    ("get_order_details", "ORD999999"),
    ("check_delay_compensation", "ORD000266"),
    ("predict_refund_risk", "ORD000266"),
    ("search_policy", "How long does a card refund take?"),
]


def tool_examples():
    """One recorded call per example, with policy texts shortened for the report."""
    examples = []
    for name, argument in EXAMPLE_CALLS:
        output = TOOLS[name](argument)
        if name == "search_policy":
            output = {"query": output["query"],
                      "results": [{"chunk_id": r["chunk_id"], "score": round(r["score"], 4)}
                                  for r in output["results"]]}
        examples.append({"tool": name, "input": argument, "output": output})
    return examples


def main():
    results = json.loads(AGENT_RESULTS.read_text(encoding="utf-8")) if AGENT_RESULTS.exists() else {}
    results["tool_examples"] = tool_examples()
    results["tool_docs"] = {name: " ".join(function.__doc__.split()) for name, function in TOOLS.items()}
    AGENT_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for example in results["tool_examples"]:
        print(example["tool"], example["input"], "->", example["output"])


if __name__ == "__main__":
    main()
