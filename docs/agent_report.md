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

## 2. Agent loop and rule table

`run_agent(message, session)` in `src/agent.py` runs four stages:

1. **Perceive**: an input dictionary with the raw text, any order ID found by the regular expression `ORD\d*` (well-formed only if it is ORD plus exactly six digits), the ticket category and confidence from Part C `classify_ticket`, and the key facts learned this turn.
2. **Reason**: validate first (empty message, malformed order ID), then pick the first matching rule of the table below and record a one-sentence Thought.
3. **Act**: call that rule's tools.
4. **Observe**: put the tool results in the Context section through Part D `build_prompt`, with the chunk that should answer first, and call `mock_llm`.

The rule table is the `RULES` constant in `src/agent.py`; this table is printed from it, and `src/check_part_e.py` runs a probe message for every rule and asserts the tools called match. Rules are tried top to bottom; the first match wins.

| rule | name | when | tools (in order) | first_context |
| --- | --- | --- | --- | --- |
| R1 | empty message | the message is empty or whitespace only | none | none: polite refusal, no prompt |
| R2 | malformed order ID | the message contains an ORD token that is not ORD plus exactly six digits | none | none: polite refusal, no prompt |
| R3 | order ID in message | the message contains a well-formed order ID (whatever its ticket category) | get_order_details, check_delay_compensation, predict_refund_risk | [P01] compensation result; if get_order_details returns not found, stop there and refuse politely |
| R4 | key-facts question | the message asks about remembered facts ("remind me", "my name", "which order", "who am I", "my city") | none | [MEMORY] key facts |
| R5 | recall question | the message asks about an earlier turn ("what did I ask/say/tell", "earlier", "previously") | none | [MEMORY] most similar earlier user turn, with turn number and similarity |
| R6 | lateness with remembered order | the message is about lateness or compensation (a lateness word, or ticket category late_delivery) and key facts hold a last order ID | get_order_details, check_delay_compensation, predict_refund_risk | [P01] compensation result for the remembered order |
| R7 | introduction | the message gave a name or city this turn and asks no question (no "?") | none | [MEMORY] key facts (acknowledgement) |
| R8 | policy question | any other message | search_policy | top policy section [Pxx]; the context is marked INSUFFICIENT when the top-1 score is below MIN_SCORE (0.21) |

Notes on the table:

- The ticket category only matters in R6 (category `late_delivery` counts as being about lateness) and in the Thought of R8. An order ID in the message always triggers `get_order_details` and `check_delay_compensation` (R3), whatever the category.
- `predict_refund_risk` runs for every order that exists. Its result goes into the Context as a `[RISK]` chunk after the compensation result, so it reaches the prompt but never the customer's answer (mock_llm reads only the first chunk).
- Every prompt also carries the key facts and the two recalled turns as `[MEMORY]` chunks after the answering chunk, and the buffer view as the conversation history.
- "Tools called" is recorded per turn as its own list, separate from the trace, so an empty list means no tool was called.

Example trace: "How long does a card refund take?" (rule R8; tools called: search_policy)

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | A policy question or issue (category refund_status): search the care policies. | search_policy | How long does a card refund take? | {"results": ["P02 0.7222", "P01 0.3790", "P05 0.3724"]} |
| 2 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P02", "P01", "P05", "MEMORY"], "sufficient": true, "history_turns": 0} | Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |

Answer: Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

Example trace: "ORD000266 was delivered so late, what do I get?" (rule R3; tools called: get_order_details, check_delay_compensation, predict_refund_risk)

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | The message names order ORD000266: look it up, apply P01 compensation and score refund risk, whatever the category (wrong_or_missing_item). | get_order_details | ORD000266 | {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406.0, "membership_level": "Gold"} |
| 2 | Order ORD000266 exists: apply policy P01 to its delay. | check_delay_compensation | ORD000266 | {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01", "promised_eta_min": 30, "actual_delivery_min": 134} |
| 3 | Score refund risk for the care team (kept out of the answer). | predict_refund_risk | ORD000266 | {"order_id": "ORD000266", "risk_probability": 0.7834393382072449, "threshold": 0.2, "at_or_above_threshold": true, "model_version": "v2"} |
| 4 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P01", "ORDER", "RISK", "MEMORY"], "sufficient": true, "history_turns": 0} | Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01] |

Answer: Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01]

## 3. Validation: three refused inputs

Validation runs before any tool. A malformed order ID or an empty message is refused with no tool called; a well-formed but unknown ID calls `get_order_details` once, gets the not-found error, and is refused before any other tool. Each was run in a fresh session:

| # | case | message | rule | tools called | answer |
| --- | --- | --- | --- | --- | --- |
| 1 | malformed order ID | 'Where is ORD00026?' | R2 | none (no tool called) | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits, for example ORD000123. Please check it and send it again. |
| 2 | empty message | '   ' | R1 | none (no tool called) | Sorry, I did not receive any message. Please tell me your question, or your order ID (ORD followed by six digits), and I will help. |
| 3 | unknown well-formed order ID | 'ORD999999 never reached me' | R3 | get_order_details | Sorry, I could not find order ORD999999. Please check the order ID and send it again. |

Trace for the malformed order ID ('Where is ORD00026?'):

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | ORD00026 is not ORD plus six digits, so it is not a valid order ID: refuse politely without calling any tool. | refuse | Where is ORD00026? | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits, for example ORD000123. Please check it and send it again. |

Trace for the empty message ('   '):

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | The message is empty, so there is nothing to act on: refuse politely. | refuse |     | Sorry, I did not receive any message. Please tell me your question, or your order ID (ORD followed by six digits), and I will help. |

Trace for the unknown well-formed order ID ('ORD999999 never reached me'):

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | The message names order ORD999999: look it up, apply P01 compensation and score refund risk, whatever the category (late_delivery). | get_order_details | ORD999999 | {"error": "order ORD999999 not found", "order_id": "ORD999999"} |
| 2 | get_order_details says ORD999999 was not found: call no other tool and refuse politely. | refuse | ORD999999 never reached me | Sorry, I could not find order ORD999999. Please check the order ID and send it again. |
