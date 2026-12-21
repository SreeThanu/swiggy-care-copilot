# Agent report (Part E)

Written by `python -m src.part_e_reports` from the output of `python -m src.tools` and `python -m src.agent`.

## 1. Tools

Four plain functions in `src/tools.py`, each returning a dictionary. An order ID must be `ORD` followed by exactly six digits; a malformed or unknown ID returns `{"error": ...}` instead of raising.

| tool | what it does and returns |
| --- | --- |
| get_order_details | Look an order up in data/processed/orders_clean.csv. Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min (actual minus promised minutes), order_value_inr and membership_level; or {"error": ...} when the ID is malformed (not ORD plus exactly six digits) or not found. |
| check_delay_compensation | Apply policy P01 exactly: a delay of 60 minutes or more earns INR 100, 30 minutes or more INR 50, otherwise INR 0. Returns order_id, delay_min, compensation_inr and policy_id ("P01"), plus promised_eta_min and actual_delivery_min; or {"error": ...}. |
| predict_refund_risk | Refund-risk probability of an order from models/model_v2.pkl. Builds the order's features with the Part A build_features (inside predict_one) and returns order_id, risk_probability, threshold, at_or_above_threshold and model_version; or {"error": ...}. |
| search_policy | Retrieve the top 3 policy sections for a query (Part D retrieve). Returns the query and a list of results, each with chunk_id, policy_id, text and cosine score, highest score first. |

Recorded calls (`python -m src.tools`):

| # | tool | input | output |
| --- | --- | --- | --- |
| 1 | get_order_details | ORD000266 | {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406.0, "membership_level": "Gold"} |
| 2 | get_order_details | ORD00026 | {"error": "malformed order ID 'ORD00026': an order ID is ORD followed by exactly six digits, for example ORD000123", "order_id": "ORD00026"} |
| 3 | get_order_details | ORD999999 | {"error": "order ORD999999 not found", "order_id": "ORD999999"} |
| 4 | check_delay_compensation | ORD000266 | {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01", "promised_eta_min": 30, "actual_delivery_min": 134} |
| 5 | predict_refund_risk | ORD000266 | {"order_id": "ORD000266", "risk_probability": 0.7834393382072449, "threshold": 0.2, "at_or_above_threshold": true, "model_version": "v2"} |
| 6 | search_policy | How long does a card refund take? | {"query": "How long does a card refund take?", "results": [{"chunk_id": "P02", "score": 0.7222}, {"chunk_id": "P01", "score": 0.379}, {"chunk_id": "P05", "score": 0.3724}]} |
