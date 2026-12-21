# API log (Part F)

Written by `python -m src.part_f_reports` from the output of `python -m src.api_log`, which starts the server as a subprocess, sends real HTTP requests with httpx, records each round-trip time on the client, and stops the server.

## 1. Starting the server

Exact command, run from the repository root (the API listens on 127.0.0.1 only):

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

The models load once at start-up; in this run the server answered its first health check 6.6 seconds after the command was started. It was stopped with SIGTERM afterwards (exit code -15, the normal result of that signal). Timings are from one run on the author's laptop and change slightly from run to run.

## 2. Requests and responses

| # | endpoint | purpose | status | time (ms) |
| --- | --- | --- | --- | --- |
| 1 | GET /health | health check | 200 | 1.6 |
| 2 | POST /predict-risk | valid order (104 minutes late) | 200 | 24.8 |
| 3 | POST /predict-risk | valid order (8 minutes late) | 200 | 6.0 |
| 4 | POST /predict-risk | invalid: customer_id missing and items_count is text | 422 | 1.0 |
| 5 | POST /triage | valid ticket | 200 | 10.9 |
| 6 | POST /triage | valid ticket | 200 | 10.4 |
| 7 | POST /triage | invalid: blank text | 422 | 1.0 |
| 8 | POST /ask | valid, session log-1 turn 1 | 200 | 27.3 |
| 9 | POST /ask | valid, session log-1 turn 2: no order ID, uses the remembered order | 200 | 29.1 |
| 10 | POST /ask | valid, new session log-2 | 200 | 23.6 |
| 11 | POST /ask | invalid: session_id missing | 422 | 0.9 |

| POST endpoint | requests | rejected (422) |
| --- | --- | --- |
| /predict-risk | 3 | 1 |
| /triage | 3 | 1 |
| /ask | 4 | 1 |

A rejected request gets HTTP 422 with a JSON body naming each invalid field; it never reaches the models and the server keeps running.

### 1. GET /health: health check

Status 200, 1.6 ms.

Response:

```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2,
  "routing_classifier": "embedding_mlp",
  "sessions": 0
}
```

### 2. POST /predict-risk: valid order (104 minutes late)

Status 200, 24.8 ms.

Request:

```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response:

```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.7834393382072449,
  "risk_threshold": 0.2,
  "flagged": true,
  "model_version": "v2"
}
```

### 3. POST /predict-risk: valid order (8 minutes late)

Status 200, 6.0 ms.

Request:

```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

Response:

```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.08409377932548523,
  "risk_threshold": 0.2,
  "flagged": false,
  "model_version": "v2"
}
```

### 4. POST /predict-risk: invalid: customer_id missing and items_count is text

Status 422, 1.0 ms.

Request:

```json
{
  "order_id": "ORD000266",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": "three",
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

Response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD000266",
        "order_date": "2026-05-08",
        "order_hour": 22,
        "city": "Bengaluru",
        "city_tier": "Metro",
        "cuisine_category": "North Indian",
        "membership_level": "Gold",
        "payment_mode": "UPI",
        "weather": "Clear",
        "items_count": "three",
        "order_value_inr": 406,
        "delivery_distance_km": 2.5,
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "restaurant_rating": 3.7,
        "customer_age": 35.0,
        "customer_tenure_days": 899,
        "orders_last_90d": 15,
        "avg_order_value_inr": 338,
        "is_high_value_order": false
      }
    },
    {
      "type": "int_parsing",
      "loc": [
        "body",
        "items_count"
      ],
      "msg": "Input should be a valid integer, unable to parse string as an integer",
      "input": "three"
    }
  ]
}
```

### 5. POST /triage: valid ticket

Status 200, 10.9 ms.

Request:

```json
{
  "text": "my order has not arrived and it is late"
}
```

Response:

```json
{
  "category": "late_delivery",
  "confidence": 0.9836761355400085,
  "classifier": "embedding_mlp"
}
```

### 6. POST /triage: valid ticket

Status 200, 10.4 ms.

Request:

```json
{
  "text": "money was debited but the payment failed"
}
```

Response:

```json
{
  "category": "payment_failure",
  "confidence": 0.9886800050735474,
  "classifier": "embedding_mlp"
}
```

### 7. POST /triage: invalid: blank text

Status 422, 1.0 ms.

Request:

```json
{
  "text": "   "
}
```

Response:

```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must contain at least one non-space character",
      "input": "   "
    }
  ]
}
```

### 8. POST /ask: valid, session log-1 turn 1

Status 200, 27.3 ms.

Request:

```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "log-1"
}
```

Response:

```json
{
  "session_id": "log-1",
  "turn": 1,
  "answer": "Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01]",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "rule": "R3",
  "trace": [
    {
      "thought": "The message names order ORD000266: look it up, apply P01 compensation and score refund risk, whatever the category (late_delivery).",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 exists: apply policy P01 to its delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01",
        "promised_eta_min": 30,
        "actual_delivery_min": 134
      }
    },
    {
      "thought": "Score refund risk for the care team (kept out of the answer).",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7834393382072449,
        "threshold": 0.2,
        "at_or_above_threshold": true,
        "model_version": "v2"
      }
    },
    {
      "thought": "Answer from the first Context chunk through the mock LLM.",
      "action": "mock_llm",
      "action_input": {
        "context_tags": [
          "P01",
          "ORDER",
          "RISK",
          "MEMORY"
        ],
        "sufficient": true,
        "history_turns": 0
      },
      "observation": "Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01]"
    }
  ]
}
```

### 9. POST /ask: valid, session log-1 turn 2: no order ID, uses the remembered order

Status 200, 29.1 ms.

Request:

```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "log-1"
}
```

Response:

```json
{
  "session_id": "log-1",
  "turn": 2,
  "answer": "Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01]",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "rule": "R6",
  "trace": [
    {
      "thought": "No order ID here, but the message is about lateness or compensation and key facts remember order ORD000266: use that order.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 exists: apply policy P01 to its delay.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01",
        "promised_eta_min": 30,
        "actual_delivery_min": 134
      }
    },
    {
      "thought": "Score refund risk for the care team (kept out of the answer).",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.7834393382072449,
        "threshold": 0.2,
        "at_or_above_threshold": true,
        "model_version": "v2"
      }
    },
    {
      "thought": "Answer from the first Context chunk through the mock LLM.",
      "action": "mock_llm",
      "action_input": {
        "context_tags": [
          "P01",
          "ORDER",
          "RISK",
          "MEMORY",
          "MEMORY"
        ],
        "sufficient": true,
        "history_turns": 2
      },
      "observation": "Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01]"
    }
  ]
}
```

### 10. POST /ask: valid, new session log-2

Status 200, 23.6 ms.

Request:

```json
{
  "message": "How long does a card refund take?",
  "session_id": "log-2"
}
```

Response:

```json
{
  "session_id": "log-2",
  "turn": 1,
  "answer": "Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "tools_called": [
    "search_policy"
  ],
  "rule": "R8",
  "trace": [
    {
      "thought": "A policy question or issue (category refund_status): search the care policies.",
      "action": "search_policy",
      "action_input": "How long does a card refund take?",
      "observation": {
        "query": "How long does a card refund take?",
        "results": [
          {
            "chunk_id": "P02",
            "policy_id": "P02",
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
            "score": 0.7221833984980168
          },
          {
            "chunk_id": "P01",
            "policy_id": "P01",
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
            "score": 0.3789564897386761
          },
          {
            "chunk_id": "P05",
            "policy_id": "P05",
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
            "score": 0.372387852702608
          }
        ]
      }
    },
    {
      "thought": "Answer from the first Context chunk through the mock LLM.",
      "action": "mock_llm",
      "action_input": {
        "context_tags": [
          "P02",
          "P01",
          "P05",
          "MEMORY"
        ],
        "sufficient": true,
        "history_turns": 0
      },
      "observation": "Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
    }
  ]
}
```

### 11. POST /ask: invalid: session_id missing

Status 422, 0.9 ms.

Request:

```json
{
  "message": "Where is my order?"
}
```

Response:

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "Where is my order?"
      }
    }
  ]
}
```

## 3. Batch versus real-time prediction

`predict_one(order_dict)` scores one cleaned order immediately; `predict_batch(input_csv, output_csv)` scores a whole file, writes `order_id`, `refund_probability` and `is_risky` to the output CSV and returns the same DataFrame. Both go through the same `score_orders` code path in `src/predict.py`. Both were timed in one process after a warm-up call that loads model v2:

| mode | calls | orders scored | total time (ms) | time per order (ms) |
| --- | --- | --- | --- | --- |
| real-time: predict_one | 100 | 100 | 442.8540 | 4.4285 |
| batch: predict_batch | 1 | 4,000 | 21.7025 | 0.0054 |

- Average of 100 `predict_one` calls: **4.43 ms** per call.
- One `predict_batch` call over all 4,000 orders: **21.7 ms** in total (510 orders at or above RISK_THRESHOLD 0.2, written to `data/processed/orders_risk_scores.csv`).
- Per order, batch is about 816 times faster: scoring all 4,000 orders one call at a time would take about 17.7 s instead of 0.02 s, because the per-call overhead (building a one-row DataFrame, features, segment lookup) is paid once per batch instead of once per order.
- Agreement: on 20 sampled orders the probabilities `predict_batch` returns in memory differ from `predict_one` by at most 0.0e+00 (required: within 1e-9); after writing and re-reading the CSV, by at most 3.2e-09 (required: 1e-6).

Which care use case suits each mode:

1. **Batch** for the nightly list of risky orders: the care team reviews every order at or above the threshold before the next day, latency does not matter, and one pass over the whole table is far cheaper per order.
2. **Batch** for monitoring and retraining checks, which compare whole days of scores and refund rates rather than single orders.
3. **Real-time** for a live chat (`/ask` and `/predict-risk`): one customer is waiting, so one order must be scored at once, and 4 ms per order is well inside a chat reply.
4. **Real-time** when an agent opens a ticket, so the risk flag reflects the order as it is now rather than as of last night's batch.
