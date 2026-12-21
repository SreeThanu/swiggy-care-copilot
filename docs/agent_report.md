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
| R7 | introduction | the message gave a name or city this turn and asks no question (no "?") | none | [MEMORY] the key facts learned this turn (acknowledgement) |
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

## 4. Memory

`Memory` in `src/memory.py` is the session object passed to `run_agent`. It has three parts:

- **Conversation buffer**: a list of `{"role": "user" or "AI", "text": ...}` dictionaries holding every turn; nothing is ever deleted from it.
- **Key facts**: a dictionary updated every turn with the name (after "I am " or "My name is ", starting with a capital letter), the city (after "from ") and the last well-formed order ID mentioned. Every read goes through `.get()` with a default, so a missing fact reads as "not given" instead of raising.
- **Vector memory**: every non-empty user turn embedded with `all-MiniLM-L6-v2` (Part C `src/embeddings.py`) and stored with its turn number; `recall(query, k=2)` returns the two most similar earlier user turns by `cosine_sim` (Part D). The current turn is stored after it is answered, so a turn never recalls itself.

**Context-window guard:** `MAX_CONTEXT_TOKENS = 150`, with tokens approximated as whitespace-separated words of each turn's text. `history_for_prompt()` walks back from the newest turn and keeps turns while the total stays within the limit, stopping at the first turn that does not fit; older turns leave only this view and stay in the buffer, the vector memory and the key facts. Every prompt holds the key facts and the two recalled turns as `[MEMORY]` context chunks and the buffer view as the conversation history.

## 5. Scripted 12-turn session

All 12 turns in one session (`python -m src.agent`). "Buffer view tokens" is the size of the buffer view sent in that turn's prompt (the turns before it); "older turns dropped" means the view holds fewer messages than the buffer (each turn adds one user and one AI message). "Tools called" is the per-turn list of tools, kept apart from the trace.

| turn | user | answer | rule | tools called | buffer view tokens | messages in view / in buffer | turns in view | older turns dropped | recalled turns (similarity) | memory component used |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Hi, I am Aarav from Pune. | Noted: your name is Aarav and your city is Pune. How can I help you today? [MEMORY] | R7 | none (no tool called) | 0 | 0 / 0 | none | no | none | key facts |
| 2 | My order ORD000266 was very late. | Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01] | R3 | get_order_details, check_delay_compensation, predict_refund_risk | 23 | 2 / 2 | 1 to 1 | no | turn 1 (0.15) | none |
| 3 | Will I get any compensation for it? | Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01] | R6 | get_order_details, check_delay_compensation, predict_refund_risk | 63 | 4 / 4 | 1 to 2 | no | turn 2 (0.11); turn 1 (0.05) | key facts (last_order_id) |
| 4 | Also what is the refund timeline for UPI? | Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | R8 | search_policy | 104 | 6 / 6 | 1 to 3 | no | turn 2 (0.27); turn 3 (0.22) | none |
| 5 | Can I use two promo codes next time? | Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | R8 | search_policy | 136 | 6 / 8 | 2 to 4 | yes | turn 2 (0.24); turn 3 (0.15) | none |
| 6 | How do I change my registered mobile number? | Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | R8 | search_policy | 135 | 6 / 10 | 3 to 5 | yes | turn 5 (0.22); turn 2 (0.13) | none |
| 7 | Do Gold members get free delivery? | Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | R8 | search_policy | 141 | 6 / 12 | 4 to 6 | yes | turn 2 (0.19); turn 3 (0.19) | none |
| 8 | The app freezes on the cart page. | App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | R8 | search_policy | 127 | 6 / 14 | 5 to 7 | yes | turn 2 (0.19); turn 7 (0.13) | none |
| 9 | What is the cancellation fee after the restaurant accepts? | Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | R8 | search_policy | 131 | 6 / 16 | 6 to 8 | yes | turn 4 (0.32); turn 7 (0.31) | none |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | R8 | search_policy | 138 | 6 / 18 | 7 to 9 | yes | turn 7 (0.42); turn 9 (0.23) | none |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav, your city is Pune, and the last order you mentioned is ORD000266. [MEMORY] | R4 | none (no tool called) | 142 | 6 / 20 | 8 to 10 | yes | turn 2 (0.49); turn 3 (0.19) | key facts |
| 12 | What did I ask earlier about changing my number? | In turn 6 (similarity 0.56) you asked: How do I change my registered mobile number? [MEMORY] | R5 | none (no tool called) | 128 | 6 / 22 | 9 to 11 | yes | turn 6 (0.56); turn 11 (0.31) | vector memory |

- The buffer view peaks at 142 tokens, within the 150-token limit. Older turns are first dropped from the view at turn 5.
- Key facts at the end of the session: name = Aarav, city = Pune, last_order_id = ORD000266.

Which memory component answered the three memory turns:

- **Turn 3** (no order ID in the message): rule R6 took order ORD000266 from the **key facts** (`last_order_id`), called get_order_details, check_delay_compensation, predict_refund_risk, and put the compensation result first: "Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01]"
- **Turn 11**: rule R4 put the **key facts** first. The buffer view held only the last 6 of 20 messages (turns 8 to 10), so turns 1 to 7, including turn 1 (name) and turn 2 (order), were no longer in it: "Your name is Aarav, your city is Pune, and the last order you mentioned is ORD000266. [MEMORY]"
- **Turn 12**: rule R5 put the top **vector memory** recall first: turn 6, similarity 0.5552 ("How do I change my registered mobile number?"). Answer: "In turn 6 (similarity 0.56) you asked: How do I change my registered mobile number? [MEMORY]"

Full trace of each turn:

**Turn 1**: "Hi, I am Aarav from Pune."

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["MEMORY"], "sufficient": true, "history_turns": 0} | Noted: your name is Aarav and your city is Pune. How can I help you today? [MEMORY] |

**Turn 2**: "My order ORD000266 was very late."

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | The message names order ORD000266: look it up, apply P01 compensation and score refund risk, whatever the category (late_delivery). | get_order_details | ORD000266 | {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406.0, "membership_level": "Gold"} |
| 2 | Order ORD000266 exists: apply policy P01 to its delay. | check_delay_compensation | ORD000266 | {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01", "promised_eta_min": 30, "actual_delivery_min": 134} |
| 3 | Score refund risk for the care team (kept out of the answer). | predict_refund_risk | ORD000266 | {"order_id": "ORD000266", "risk_probability": 0.7834393382072449, "threshold": 0.2, "at_or_above_threshold": true, "model_version": "v2"} |
| 4 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P01", "ORDER", "RISK", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 2} | Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01] |

**Turn 3**: "Will I get any compensation for it?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | No order ID here, but the message is about lateness or compensation and key facts remember order ORD000266: use that order. | get_order_details | ORD000266 | {"order_id": "ORD000266", "city": "Bengaluru", "payment_mode": "UPI", "promised_eta_min": 30, "actual_delivery_min": 134, "delay_min": 104, "order_value_inr": 406.0, "membership_level": "Gold"} |
| 2 | Order ORD000266 exists: apply policy P01 to its delay. | check_delay_compensation | ORD000266 | {"order_id": "ORD000266", "delay_min": 104, "compensation_inr": 100, "policy_id": "P01", "promised_eta_min": 30, "actual_delivery_min": 134} |
| 3 | Score refund risk for the care team (kept out of the answer). | predict_refund_risk | ORD000266 | {"order_id": "ORD000266", "risk_probability": 0.7834393382072449, "threshold": 0.2, "at_or_above_threshold": true, "model_version": "v2"} |
| 4 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P01", "ORDER", "RISK", "MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 4} | Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01] |

**Turn 4**: "Also what is the refund timeline for UPI?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | A policy question or issue (category refund_status): search the care policies. | search_policy | Also what is the refund timeline for UPI? | {"results": ["P02 0.5639", "P12 0.3721", "P05 0.3426"]} |
| 2 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P02", "P12", "P05", "MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |

**Turn 5**: "Can I use two promo codes next time?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | A policy question or issue (category app_or_account): search the care policies. | search_policy | Can I use two promo codes next time? | {"results": ["P08 0.6416", "P06 0.2859", "P09 0.2817"]} |
| 2 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P08", "P06", "P09", "MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | Promo Codes and Discounts: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |

**Turn 6**: "How do I change my registered mobile number?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | A policy question or issue (category app_or_account): search the care policies. | search_policy | How do I change my registered mobile number? | {"results": ["P09 0.6368", "P08 0.1051", "P10 0.0950"]} |
| 2 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P09", "P08", "P10", "MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | Account and Mobile Number Changes: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |

**Turn 7**: "Do Gold members get free delivery?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | A policy question or issue (category wrong_or_missing_item): search the care policies. | search_policy | Do Gold members get free delivery? | {"results": ["P11 0.7700", "P06 0.4507", "P01 0.3081"]} |
| 2 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P11", "P06", "P01", "MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | Gold Membership Benefits: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |

**Turn 8**: "The app freezes on the cart page."

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | A policy question or issue (category app_or_account): search the care policies. | search_policy | The app freezes on the cart page. | {"results": ["P10 0.5539", "P07 0.1576", "P06 0.1484"]} |
| 2 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P10", "P07", "P06", "MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | App Problems: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |

**Turn 9**: "What is the cancellation fee after the restaurant accepts?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | A policy question or issue (category refund_status): search the care policies. | search_policy | What is the cancellation fee after the restaurant accepts? | {"results": ["P07 0.7851", "P05 0.3702", "P04 0.3611"]} |
| 2 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P07", "P05", "P04", "MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | Order Cancellation: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |

**Turn 10**: "Is Cash on Delivery allowed for a 2500 rupee order?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | A policy question or issue (category payment_failure): search the care policies. | search_policy | Is Cash on Delivery allowed for a 2500 rupee order? | {"results": ["P06 0.7241", "P08 0.3246", "P11 0.2580"]} |
| 2 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["P06", "P08", "P11", "MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | Cash on Delivery Rules: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |

**Turn 11**: "Remind me which order I complained about and what is my name?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | Your name is Aarav, your city is Pune, and the last order you mentioned is ORD000266. [MEMORY] |

**Turn 12**: "What did I ask earlier about changing my number?"

| step | thought | action | action_input | observation |
| --- | --- | --- | --- | --- |
| 1 | Answer from the first Context chunk through the mock LLM. | mock_llm | {"context_tags": ["MEMORY", "MEMORY", "MEMORY"], "sufficient": true, "history_turns": 6} | In turn 6 (similarity 0.56) you asked: How do I change my registered mobile number? [MEMORY] |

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

## 6. Scenario evaluation

Each scenario runs in a fresh session. The promised and actual minutes in the brief's message column are treated as expected values and checked against `get_order_details`. A scenario matches only if every expected value matches and, for compensation scenarios, the answer itself states the delay and the INR amount.

| # | message | tools called | compensation (INR) | expected | result | matches |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 100 | promised 30, actual 134: delay 104, INR 100, policy P01 | promised 30, actual 134: delay 104, INR 100, cites P01 | yes |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk | 50 | promised 41, actual 99: delay 58, INR 50, policy P01 | promised 41, actual 99: delay 58, INR 50, cites P01 | yes |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk | 50 | promised 37, actual 67: delay 30, INR 50, policy P01 | promised 37, actual 67: delay 30, INR 50, cites P01 | yes |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | 0 | promised 31, actual 60: delay 29, INR 0 | promised 31, actual 60: delay 29, INR 0 | yes |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 0 | promised 29, actual 37: delay 8, INR 0 | promised 29, actual 37: delay 8, INR 0 | yes |
| 6 | ORD999999 never reached me | get_order_details | n/a | only get_order_details; polite refusal | refused | yes |
| 7 | Where is ORD00026? | none (no tool called) | n/a | no tool; polite refusal | refused | yes |
| 8 | How long does a card refund take? | search_policy | n/a | tools search_policy; cites P02 | cites P02 | yes |

**8 of 8 scenarios match the expected values**. Boundary cases: delay 30 minutes gives INR 50 (as expected); delay 29 minutes gives INR 0 (as expected).

| # | answer |
| --- | --- |
| 1 | Order ORD000266 was delivered 104 minutes late (promised 30 minutes, actual 134). Under policy P01 a delay of 60 minutes or more earns a INR 100 wallet credit, added automatically within 24 hours. [P01] |
| 2 | Order ORD000047 was delivered 58 minutes late (promised 41 minutes, actual 99). Under policy P01 a delay of 30 minutes or more earns a INR 50 wallet credit, added automatically within 24 hours. [P01] |
| 3 | Order ORD000009 was delivered 30 minutes late (promised 37 minutes, actual 67). Under policy P01 a delay of 30 minutes or more earns a INR 50 wallet credit, added automatically within 24 hours. [P01] |
| 4 | Order ORD000001 was delivered 29 minutes late (promised 31 minutes, actual 60). Under policy P01 compensation starts at a delay of 30 minutes, so this order gets INR 0. [P01] |
| 5 | Order ORD000002 was delivered 8 minutes late (promised 29 minutes, actual 37). Under policy P01 compensation starts at a delay of 30 minutes, so this order gets INR 0. [P01] |
| 6 | Sorry, I could not find order ORD999999. Please check the order ID and send it again. |
| 7 | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by exactly six digits, for example ORD000123. Please check it and send it again. |
| 8 | Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |

## 7. Single agent or several

1. One agent is enough here: 4 cheap, deterministic tools, 8 rules in its table, and one customer conversation at a time.
2. Every rule needs the same shared state (key facts, buffer, recalled turns), and one loop keeps that state in one place with one trace that is easy to audit.
3. Splitting would add hand-offs that can lose context (turn 3 only works because the remembered order is next to the compensation tool) without adding any ability.
4. I would split it if the work grew: a real LLM with long reasoning per step, many more tools, actions with side effects such as issuing refunds, or a separate approval step.
5. Then: a **Triage agent** (classify_ticket, validation, memory) hands the category, the validated order ID and the key facts to a specialist.
6. An **Order agent** (get_order_details, check_delay_compensation, predict_refund_risk) returns the delay, the INR amount, the policy ID and the risk flag.
7. A **Policy agent** (search_policy, MIN_SCORE check) returns the cited policy chunk or "insufficient".
8. A **Response agent** builds the prompt from those results plus the buffer view and writes the answer; a human approves any credit above a limit before it is issued.
