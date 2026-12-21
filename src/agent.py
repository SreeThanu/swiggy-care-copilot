"""Part E: the care agent (Perceive, Reason, Act, Observe).

run_agent(message, session) reads one customer message, validates it,
chooses tools by the rule table RULES (first matching rule wins), calls
them, and answers through build_prompt and mock_llm from Part D. The same
RULES table is printed in docs/agent_report.md, so report and code cannot
drift apart.

Run from the repository root:
    python -m src.agent
"""
import json
import re

from src.config import AGENT_RESULTS
from src.llm import MIN_SCORE, as_tag_and_text, build_prompt, mock_llm
from src.memory import MAX_CONTEXT_TOKENS, Memory, count_tokens
from src.text import classify_ticket
from src.tools import COMPENSATION_TIERS, TOOLS

ORDER_TOKEN = re.compile(r"\bORD\d*\b")
WELL_FORMED_ORDER = re.compile(r"^ORD\d{6}$")
LATENESS_WORDS = re.compile(r"\b(late|delay|delayed|compensation|compensate|wait|waited|waiting)\b",
                            flags=re.IGNORECASE)
KEY_FACTS_QUESTION = re.compile(r"\b(remind me|my name|who am i|which order|my city)\b",
                                flags=re.IGNORECASE)
RECALL_QUESTION = re.compile(r"\b(what did i (ask|say|tell)|earlier|previously)\b",
                             flags=re.IGNORECASE)
LATE_CATEGORY = "late_delivery"
ORDER_TOOLS = ["get_order_details", "check_delay_compensation", "predict_refund_risk"]

# The rule table. Rules are tried in order and the first match wins.
# "tools" lists the tools called, in order; for the order rules,
# get_order_details runs first and the others run only if the order exists.
RULES = [
    {"id": "R1", "name": "empty message",
     "when": "the message is empty or whitespace only",
     "tools": [], "first_context": "none: polite refusal, no prompt"},
    {"id": "R2", "name": "malformed order ID",
     "when": "the message contains an ORD token that is not ORD plus exactly six digits",
     "tools": [], "first_context": "none: polite refusal, no prompt"},
    {"id": "R3", "name": "order ID in message",
     "when": "the message contains a well-formed order ID (whatever its ticket category)",
     "tools": ORDER_TOOLS,
     "first_context": "[P01] compensation result; if get_order_details returns not found, "
                      "stop there and refuse politely"},
    {"id": "R4", "name": "key-facts question",
     "when": "the message asks about remembered facts (\"remind me\", \"my name\", "
             "\"which order\", \"who am I\", \"my city\")",
     "tools": [], "first_context": "[MEMORY] key facts"},
    {"id": "R5", "name": "recall question",
     "when": "the message asks about an earlier turn (\"what did I ask/say/tell\", "
             "\"earlier\", \"previously\")",
     "tools": [], "first_context": "[MEMORY] most similar earlier user turn, with turn number "
                                   "and similarity"},
    {"id": "R6", "name": "lateness with remembered order",
     "when": "the message is about lateness or compensation (a lateness word, or ticket "
             "category late_delivery) and key facts hold a last order ID",
     "tools": ORDER_TOOLS, "first_context": "[P01] compensation result for the remembered order"},
    {"id": "R7", "name": "introduction",
     "when": "the message gave a name or city this turn and asks no question (no \"?\")",
     "tools": [], "first_context": "[MEMORY] the key facts learned this turn (acknowledgement)"},
    {"id": "R8", "name": "policy question",
     "when": "any other message",
     "tools": ["search_policy"],
     "first_context": f"top policy section [Pxx]; the context is marked INSUFFICIENT when the "
                      f"top-1 score is below MIN_SCORE ({MIN_SCORE})"},
]
RULES_BY_ID = {rule["id"]: rule for rule in RULES}

REFUSALS = {
    "R1": "Sorry, I did not receive any message. Please tell me your question, or your "
          "order ID (ORD followed by six digits), and I will help.",
    "R2": "Sorry, {token} is not a valid order ID. Order IDs are ORD followed by exactly six "
          "digits, for example ORD000123. Please check it and send it again.",
    "not_found": "Sorry, I could not find order {order_id}. Please check the order ID and "
                 "send it again.",
}


# ------------------------------------------------------------------ perceive
def perceive(message, session):
    """The input dictionary: raw text, order IDs found by regular expression,
    the ticket category from classify_ticket, and the key facts learned."""
    text = message if isinstance(message, str) else ""
    tokens = ORDER_TOKEN.findall(text)
    well_formed = [t for t in tokens if WELL_FORMED_ORDER.match(t)]
    malformed = [t for t in tokens if not WELL_FORMED_ORDER.match(t)]
    category, confidence = (classify_ticket(text) if text.strip() else (None, None))
    learned = session.update_key_facts(text) if text.strip() else {}
    return {"text": text, "order_id": well_formed[0] if well_formed else None,
            "malformed_order_id": malformed[0] if malformed else None,
            "category": category, "category_confidence": confidence, "facts_learned": learned}


# -------------------------------------------------------------------- reason
def is_about_lateness(perceived):
    """A lateness word in the message, or the ticket category late_delivery."""
    return bool(LATENESS_WORDS.search(perceived["text"])) or perceived["category"] == LATE_CATEGORY


def choose_rule(perceived, session):
    """The first rule of RULES that matches, with the order ID it acts on
    and a short Thought explaining the choice."""
    text = perceived["text"]
    if not text.strip():
        return "R1", None, "The message is empty, so there is nothing to act on: refuse politely."
    if perceived["malformed_order_id"]:
        token = perceived["malformed_order_id"]
        return "R2", None, (f"{token} is not ORD plus six digits, so it is not a valid order "
                            "ID: refuse politely without calling any tool.")
    if perceived["order_id"]:
        order_id = perceived["order_id"]
        return "R3", order_id, (f"The message names order {order_id}: look it up, apply P01 "
                                "compensation and score refund risk, whatever the category "
                                f"({perceived['category']}).")
    if KEY_FACTS_QUESTION.search(text):
        return "R4", None, "The customer asks what I remember about them: answer from key facts."
    if RECALL_QUESTION.search(text):
        return "R5", None, "The customer asks about an earlier turn: recall it from vector memory."
    remembered = session.fact("last_order_id", None)
    if is_about_lateness(perceived) and remembered:
        return "R6", remembered, (f"No order ID here, but the message is about lateness or "
                                  f"compensation and key facts remember order {remembered}: "
                                  "use that order.")
    if perceived["facts_learned"] and "?" not in text:
        return "R7", None, ("The customer introduced themselves and asked nothing: acknowledge "
                            "the key facts.")
    return "R8", None, (f"A policy question or issue (category {perceived['category']}): "
                        "search the care policies.")


# ---------------------------------------------------------- context chunks
def compensation_text(result):
    """The compensation result as a sentence for a [P01] context chunk."""
    delay, amount = result["delay_min"], result["compensation_inr"]
    timing = (f"was delivered {delay} minutes late" if delay >= 0
              else f"arrived {-delay} minutes early")
    sentence = (f"Order {result['order_id']} {timing} (promised {result['promised_eta_min']} "
                f"minutes, actual {result['actual_delivery_min']}).")
    if amount:
        minimum = next(m for m, a in COMPENSATION_TIERS if a == amount)
        return (sentence + f" Under policy P01 a delay of {minimum} minutes or more earns a "
                f"INR {amount} wallet credit, added automatically within 24 hours.")
    smallest = min(m for m, _ in COMPENSATION_TIERS)
    return (sentence + f" Under policy P01 compensation starts at a delay of {smallest} "
            "minutes, so this order gets INR 0.")


def order_text(details):
    """Order details as a sentence for an [ORDER] context chunk."""
    return (f"Order {details['order_id']}: {details['city']}, paid by {details['payment_mode']}, "
            f"INR {details['order_value_inr']:.0f}, membership {details['membership_level']}.")


def risk_text(risk):
    """Refund-risk result as a sentence for a [RISK] context chunk (internal)."""
    flag = "at or above" if risk["at_or_above_threshold"] else "below"
    return (f"Refund risk {risk['risk_probability']:.2f} from model {risk['model_version']}, "
            f"{flag} the threshold {risk['threshold']}.")


def recalled_text(recalled):
    """One recalled user turn as a sentence for a [MEMORY] context chunk."""
    return (f"In turn {recalled['turn']} (similarity {recalled['similarity']:.2f}) you asked: "
            f"{recalled['text']}")


# ---------------------------------------------------------------- run_agent
def trace_entry(thought, action, action_input, observation):
    """One Thought, Action, Observation step."""
    return {"thought": thought, "action": action, "action_input": action_input,
            "observation": observation}


def run_agent(message, session=None):
    """Answer one customer message in a session (a Memory; a new one if None).

    Perceive the message, Reason with the rule table, Act by calling the
    chosen tools, Observe the results through build_prompt and mock_llm.
    Returns the answer, the trace (thought, action, action_input,
    observation per step), the tools called, the rule used, the buffer view
    and recall statistics, and the memory component that supplied the
    answer."""
    session = session if session is not None else Memory()
    session.turn += 1
    turn = session.turn
    perceived = perceive(message, session)
    rule_id, order_id, thought = choose_rule(perceived, session)
    history = session.history_for_prompt()
    view = session.buffer_view_stats()
    recalled = session.recall(perceived["text"], k=2) if perceived["text"].strip() else []
    trace, tools_called, chunks = [], [], []
    memory_source = None
    answer = None

    def call(tool, argument, why):
        output = TOOLS[tool](argument)
        tools_called.append(tool)
        trace.append(trace_entry(why, tool, argument, output))
        return output

    if rule_id == "R1":
        answer = REFUSALS["R1"]
    elif rule_id == "R2":
        answer = REFUSALS["R2"].format(token=perceived["malformed_order_id"])
    elif rule_id in ("R3", "R6"):
        details = call("get_order_details", order_id, thought)
        if "error" in details:
            answer = REFUSALS["not_found"].format(order_id=order_id)
            thought = (f"get_order_details says {order_id} was not found: call no other tool "
                       "and refuse politely.")
        else:
            compensation = call("check_delay_compensation", order_id,
                                f"Order {order_id} exists: apply policy P01 to its delay.")
            risk = call("predict_refund_risk", order_id,
                        "Score refund risk for the care team (kept out of the answer).")
            chunks = [("P01", compensation_text(compensation)), ("ORDER", order_text(details)),
                      ("RISK", risk_text(risk))]
            if rule_id == "R6":
                memory_source = "key facts (last_order_id)"
    elif rule_id == "R4":
        chunks = [("MEMORY", session.key_facts_text())]
        memory_source = "key facts"
    elif rule_id == "R5":
        chunks = [("MEMORY", recalled_text(recalled[0]))] if recalled else []
        memory_source = "vector memory"
    elif rule_id == "R7":
        learned = perceived["facts_learned"]
        noted = " and ".join(f"your {key} is {value}" for key, value in learned.items())
        chunks = [("MEMORY", f"Noted: {noted}. How can I help you today?")]
        memory_source = "key facts"
    else:
        found = call("search_policy", perceived["text"], thought)
        chunks = found["results"]

    sufficient = True
    if answer is None:
        if rule_id == "R8":
            sufficient = bool(chunks) and chunks[0]["score"] >= MIN_SCORE
        elif rule_id == "R5" and not chunks:
            sufficient = False
        # Every prompt also carries the key facts and the recalled turns, after the chunk
        # that should answer, so mock_llm (first chunk only) is not distracted by them.
        extra = [("MEMORY", session.key_facts_text())] if rule_id not in ("R4", "R7") else []
        extra += [("MEMORY", recalled_text(r)) for r in recalled
                  if not (rule_id == "R5" and r is recalled[0])]
        prompt = build_prompt(perceived["text"], chunks + extra, history, sufficient=sufficient)
        answer = mock_llm(prompt)
        context_tags = [as_tag_and_text(c)[0] for c in chunks + extra] if sufficient else []
        trace.append(trace_entry(
            "Answer from the first Context chunk through the mock LLM.", "mock_llm",
            {"context_tags": context_tags, "sufficient": sufficient,
             "history_turns": len(history)}, answer))
    else:
        trace.append(trace_entry(thought, "refuse", perceived["text"], answer))

    session.add_turn("user", perceived["text"])
    session.add_turn("AI", answer)
    session.remember(turn, perceived["text"])
    return {"turn": turn, "message": perceived["text"], "answer": answer, "trace": trace,
            "tools_called": tools_called, "rule": rule_id, "perceived": perceived,
            "order_id_used": order_id, "buffer_view": view, "recalled": recalled,
            "memory_source": memory_source, "sufficient": sufficient}


# ---------------------------------------------------------------------- main
SCRIPTED_SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

# The brief's scenarios. The promised and actual minutes in the brief's message
# column are annotations to confirm the rows, so they are expected values here,
# not part of the message.
SCENARIOS = [
    {"message": "ORD000266 was delivered so late, what do I get?",
     "expected": {"promised": 30, "actual": 134, "delay_min": 104, "compensation_inr": 100, "policy_id": "P01"}},
    {"message": "Order ORD000047 arrived late",
     "expected": {"promised": 41, "actual": 99, "delay_min": 58, "compensation_inr": 50, "policy_id": "P01"}},
    {"message": "ORD000009 reached after a long wait",
     "expected": {"promised": 37, "actual": 67, "delay_min": 30, "compensation_inr": 50, "policy_id": "P01"}},
    {"message": "ORD000001 was a bit late",
     "expected": {"promised": 31, "actual": 60, "delay_min": 29, "compensation_inr": 0}},
    {"message": "ORD000002 was fine, just checking the status",
     "expected": {"promised": 29, "actual": 37, "delay_min": 8, "compensation_inr": 0}},
    {"message": "ORD999999 never reached me",
     "expected": {"tools": ["get_order_details"], "refused": True}},
    {"message": "Where is ORD00026?",
     "expected": {"tools": [], "refused": True}},
    {"message": "How long does a card refund take?",
     "expected": {"tools": ["search_policy"], "cited": "P02"}},
]


def tool_output(run, tool):
    """The observation of the first call of a tool in a run's trace, or None."""
    return next((step["observation"] for step in run["trace"] if step["action"] == tool), None)


def score_scenario(scenario, run):
    """Compare one scenario run with its expected values."""
    expected = scenario["expected"]
    compensation = tool_output(run, "check_delay_compensation") or {}
    details = tool_output(run, "get_order_details") or {}
    cited = re.search(r"\[([A-Za-z0-9_-]+)\]$", run["answer"])
    actual = {"tools": run["tools_called"], "delay_min": compensation.get("delay_min"),
              "compensation_inr": compensation.get("compensation_inr"),
              "policy_id": compensation.get("policy_id"),
              "promised": details.get("promised_eta_min"), "actual": details.get("actual_delivery_min"),
              "cited": cited.group(1) if cited else None,
              "refused": run["rule"] in ("R1", "R2") or "error" in details}
    checks = {}
    for key, value in expected.items():
        checks[key] = actual[key] == value
    if "compensation_inr" in expected:
        checks["answer states delay and INR"] = (f"{expected['delay_min']} minutes" in run["answer"]
                                                 and f"INR {expected['compensation_inr']}" in run["answer"])
    if expected.get("policy_id"):
        checks["answer cites policy"] = actual["cited"] == expected["policy_id"]
    return {"actual": actual, "checks": checks, "match": all(checks.values())}


INVALID_INPUTS = [
    ("malformed order ID", "Where is ORD00026?"),
    ("empty message", "   "),
    ("unknown well-formed order ID", "ORD999999 never reached me"),
]


def compact_turn(result):
    """A run_agent result plus the answer's word count, for the results file."""
    return {**result, "answer_words": count_tokens(result["answer"])}


def main():
    results = json.loads(AGENT_RESULTS.read_text(encoding="utf-8")) if AGENT_RESULTS.exists() else {}
    results["rules"] = RULES
    results["example_runs"] = [compact_turn(run_agent(m)) for m in
                               ["How long does a card refund take?",
                                "ORD000266 was delivered so late, what do I get?"]]
    session = Memory()
    results["session"] = [compact_turn(run_agent(message, session)) for message in SCRIPTED_SESSION]
    results["session_key_facts"] = dict(session.key_facts)
    results["max_context_tokens"] = MAX_CONTEXT_TOKENS
    results["scenarios"] = []
    for number, scenario in enumerate(SCENARIOS, start=1):
        run = compact_turn(run_agent(scenario["message"]))
        results["scenarios"].append({"number": number, "expected": scenario["expected"],
                                     **score_scenario(scenario, run), "run": run})
    results["invalid_inputs"] = [{"case": case, **compact_turn(run_agent(message))}
                                 for case, message in INVALID_INPUTS]
    for scenario in results["scenarios"]:
        print(scenario["number"], scenario["match"], scenario["checks"])
    for run in results["example_runs"] + results["invalid_inputs"]:
        print(run["rule"], run["tools_called"], "->", run["answer"])
    AGENT_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
