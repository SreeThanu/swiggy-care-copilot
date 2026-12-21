"""Part D: the prompt builder, the deterministic mock LLM and answer().

The static part of the prompt lives in prompts/system_prompt.md. Every
context chunk is a (source tag, text) pair: the tag is a policy ID such as
P05 or MEMORY. mock_llm answers only from the first chunk, so callers (the
Part E agent) put the chunk that should answer first: a tool result, the
remembered key facts or a recalled turn.

No network service is called anywhere in this module.
"""
import json
import re

import pandas as pd

from src.config import ORDERS_CLEAN, RAG_RESULTS, SECTION_STORE, SYSTEM_PROMPT
from src.rag import EVALUATION_QUESTIONS, load_store, retrieve

NO_POLICY_ANSWER = "No policy found for this question."
INSUFFICIENT_MARKER = "INSUFFICIENT"
MAX_ANSWER_WORDS = 80            # answers must stay under this many words
TOP_K = 3

# Minimum top-1 cosine score for the retrieved context to count as
# sufficient: the midpoint, rounded to 2 decimals, of the gap between the
# highest out-of-scope top-1 score and the lowest correctly retrieved
# in-scope top-1 score (docs/rag_report.md section 6, recomputed and checked
# by src/check_part_d.py).
MIN_SCORE = 0.21

SECTION_HEADER = re.compile(r"^## (.+)$", flags=re.MULTILINE)
CHUNK_LINE = re.compile(r"^\[([A-Za-z0-9_-]+)\]\s*(.*)$")
POLICY_HEADING = re.compile(r"^##\s*(P\d{2})\s*-\s*(.+?)\s*\n", flags=re.MULTILINE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"[a-z0-9]+")


# ------------------------------------------------------------------- prompt
def prompt_template():
    """The static prompt: prompts/system_prompt.md from its "## Goal" heading on."""
    text = SYSTEM_PROMPT.read_text(encoding="utf-8")
    goal = re.search(r"^## Goal$", text, flags=re.MULTILINE)
    return text[goal.start():].rstrip() + "\n"


def as_tag_and_text(chunk):
    """Normalise a chunk to (source tag, one-line text).

    Accepts a (tag, text) pair or a dict with "source", "policy_id" or
    "chunk_id" and "text" (as retrieve returns). A policy section's
    "## P05 - Title" heading line becomes "Title: " in front of its body."""
    if isinstance(chunk, dict):
        tag = chunk.get("source") or chunk.get("policy_id") or chunk.get("chunk_id")
        text = chunk["text"]
    else:
        tag, text = chunk
    text = POLICY_HEADING.sub(lambda m: f"{m.group(2)}: ", str(text).strip())
    return str(tag).strip("[] "), " ".join(text.split())


def format_history(history):
    """Conversation turns (dicts with role and text) as "role: text" lines."""
    lines = [f"{turn.get('role', 'user')}: {' '.join(str(turn.get('text', '')).split())}"
             for turn in (history or [])]
    return "\n".join(lines) if lines else "(none)"


def build_prompt(query, chunks, history=None, sufficient=True):
    """The full prompt as one string, with the labelled sections Goal, Context,
    Constraint, Format and Example from prompts/system_prompt.md, followed by
    the conversation history and the question.

    Each context chunk becomes one line "[TAG] text", in the order given.
    When `sufficient` is False or there are no chunks, the Context section
    is the single word INSUFFICIENT."""
    pairs = [as_tag_and_text(chunk) for chunk in (chunks or [])]
    context = ("\n".join(f"[{tag}] {text}" for tag, text in pairs)
               if sufficient and pairs else INSUFFICIENT_MARKER)
    return (prompt_template()
            .replace("{context}", context)
            .replace("{history}", format_history(history))
            .replace("{question}", " ".join(str(query).split())))


# ----------------------------------------------------------------- mock LLM
def prompt_section(prompt, name):
    """The body of one "## name" section of a prompt (up to the next "## ")."""
    headers = list(SECTION_HEADER.finditer(prompt))
    for position, header in enumerate(headers):
        if header.group(1).strip() == name:
            end = headers[position + 1].start() if position + 1 < len(headers) else len(prompt)
            return prompt[header.end():end].strip()
    return ""


def fit_word_limit(text, question, limit):
    """`text` itself when it has at most `limit` words; otherwise its most
    relevant whole sentences (most question words, then earliest) that fit,
    in their original order, cut to `limit` words as a last resort."""
    if len(text.split()) <= limit:
        return text
    sentences = SENTENCE_END.split(text)
    question_words = set(WORD.findall(question.lower()))
    ranked = sorted(range(len(sentences)),
                    key=lambda i: (-len(question_words & set(WORD.findall(sentences[i].lower()))), i))
    chosen, used = [], 0
    for index in ranked:
        words = len(sentences[index].split())
        if used + words <= limit:
            chosen.append(index)
            used += words
    if not chosen:
        return " ".join(sentences[ranked[0]].split()[:limit])
    return " ".join(sentences[i] for i in sorted(chosen))


def mock_llm(prompt):
    """A deterministic stand-in for an LLM.

    Reads only the prompt's Context section. If the context is marked
    INSUFFICIENT (or holds no tagged chunk), returns exactly
    "No policy found for this question.". Otherwise answers from the first
    context chunk alone: its text, shortened to whole sentences if needed so
    the whole answer stays under MAX_ANSWER_WORDS words, followed by that
    chunk's source tag in square brackets, e.g. "[P05]" or "[MEMORY]"."""
    context = prompt_section(prompt, "Context")
    first_line = next((line for line in context.splitlines() if line.strip()), "")
    match = CHUNK_LINE.match(first_line.strip())
    if first_line.strip() == INSUFFICIENT_MARKER or not match:
        return NO_POLICY_ANSWER
    tag, text = match.group(1), match.group(2).strip()
    citation = f"[{tag}]"
    body = fit_word_limit(text, prompt_section(prompt, "Question"),
                          MAX_ANSWER_WORDS - 1 - len(citation.split()))
    return f"{body} {citation}"


# ------------------------------------------------------------------- answer
def answer_details(query, history=None, k=TOP_K, store=SECTION_STORE, min_score=None):
    """Retrieve the top k policy chunks, decide whether the context is
    sufficient (top-1 cosine score at least MIN_SCORE), build the prompt and
    call mock_llm. Returns a dict with the answer and everything used."""
    min_score = MIN_SCORE if min_score is None else min_score
    retrieved = retrieve(query, k=k, store=store)
    top_score = retrieved[0]["score"] if retrieved else 0.0
    sufficient = top_score >= min_score
    prompt = build_prompt(query, retrieved, history, sufficient=sufficient)
    return {"query": query, "answer": mock_llm(prompt), "top_score": top_score,
            "sufficient": sufficient, "retrieved": [r["chunk_id"] for r in retrieved],
            "prompt": prompt}


def answer(query):
    """Answer a care-policy question from the handbook (string answer)."""
    return answer_details(query)["answer"]


# ---------------------------------------------------------- MIN_SCORE evidence
OUT_OF_SCOPE_QUESTIONS = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def choose_min_score(in_scope_rows, out_of_scope_scores):
    """MIN_SCORE from evidence: the midpoint, rounded to 2 decimals, between
    the highest out-of-scope top-1 score and the lowest top-1 score of an
    in-scope question whose top-1 chunk is the correct policy."""
    lowest_correct = min(row["top1_score"] for row in in_scope_rows if row["hit1"])
    highest_out = max(out_of_scope_scores)
    return {"lowest_correct_in_scope": lowest_correct,
            "highest_out_of_scope": highest_out,
            "gap": lowest_correct - highest_out,
            "midpoint": (lowest_correct + highest_out) / 2,
            "chosen": round((lowest_correct + highest_out) / 2, 2)}


# -------------------------------------------------------------- demonstration
DEMO_ORDER_ID = "ORD000266"


def demo_tool_chunk(order_id=DEMO_ORDER_ID):
    """A tool-result chunk built from the real cleaned order, in the form the
    Part E agent will pass it (tagged with the policy that decides it)."""
    orders = pd.read_csv(ORDERS_CLEAN)
    order = orders.loc[orders["order_id"] == order_id].iloc[0]
    delay = int(order["actual_delivery_min"] - order["promised_eta_min"])
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return ("P01", f"Order {order_id} was delivered {delay} minutes late (promised "
                   f"{int(order['promised_eta_min'])} minutes, actual "
                   f"{int(order['actual_delivery_min'])}). Under policy P01 the customer "
                   f"receives a INR {amount} wallet credit, added automatically within 24 hours.")


def demonstrations():
    """Prompt and mock_llm behaviour for docs/rag_report.md section 5."""
    entries, _ = load_store(SECTION_STORE)
    sections = {entry["chunk_id"]: entry for entry in entries}
    card = answer_details("How long does a card refund take?")
    refusal = answer_details("What is the capital of Australia?")
    tool_chunk = demo_tool_chunk()
    memory_chunk = ("MEMORY", f"Key facts: order mentioned {DEMO_ORDER_ID}; issue late delivery; "
                              "compensation already explained.")
    swapped_question = "Will I get any compensation for my late order?"
    cases = [
        ("retrieved policy (answer)", card["prompt"]),
        ("context marked INSUFFICIENT (answer)", refusal["prompt"]),
        ("tool result first, then policy", build_prompt(swapped_question, [tool_chunk, sections["P01"]])),
        ("policy first, then tool result", build_prompt(swapped_question, [sections["P01"], tool_chunk])),
        ("MEMORY key facts first", build_prompt("Which order did I complain about?",
                                                [memory_chunk, sections["P01"]])),
    ]
    rows = []
    for label, prompt in cases:
        reply = mock_llm(prompt)
        first = next((l for l in prompt_section(prompt, "Context").splitlines() if l.strip()), "")
        rows.append({"case": label, "first_context_line": first[:60] + ("..." if len(first) > 60 else ""),
                     "answer": reply, "words": len(reply.split()),
                     "deterministic": mock_llm(prompt) == reply})
    policy_answer_words = {pid: len(mock_llm(build_prompt("policy", [entry])).split())
                           for pid, entry in sections.items()}
    return {"example_prompt": card["prompt"], "cases": rows,
            "policy_answer_words": policy_answer_words,
            "max_answer_words": MAX_ANSWER_WORDS}


def cited_tag(reply):
    """The source tag at the end of an answer, or None for a refusal."""
    match = re.search(r"\[([A-Za-z0-9_-]+)\]$", reply.strip())
    return match.group(1) if match else None


def hallucination_check(in_scope, out_of_scope=OUT_OF_SCOPE_QUESTIONS):
    """Run answer_details on labelled in-scope (question, policy) pairs and on
    out-of-scope questions; one row per query."""
    rows = []
    for question, correct in in_scope:
        detail = answer_details(question)
        rows.append({"query": question, "scope": "in-scope", "expected": correct,
                     "top1": detail["retrieved"][0], "top1_score": detail["top_score"],
                     "answer": detail["answer"], "cited": cited_tag(detail["answer"]),
                     "refused": detail["answer"] == NO_POLICY_ANSWER})
    for question in out_of_scope:
        detail = answer_details(question)
        rows.append({"query": question, "scope": "out-of-scope", "expected": "refuse",
                     "top1": detail["retrieved"][0], "top1_score": detail["top_score"],
                     "answer": detail["answer"], "cited": cited_tag(detail["answer"]),
                     "refused": detail["answer"] == NO_POLICY_ANSWER})
    for row in rows:
        row["correct"] = (row["refused"] if row["scope"] == "out-of-scope"
                          else row["cited"] == row["expected"])
    inside = [r for r in rows if r["scope"] == "in-scope"]
    outside = [r for r in rows if r["scope"] == "out-of-scope"]
    return {"rows": rows,
            "in_scope_correct_policy": sum(r["correct"] for r in inside),
            "in_scope_wrongly_refused": sum(r["refused"] for r in inside),
            "in_scope_wrong_policy": sum(not r["correct"] and not r["refused"] for r in inside),
            "in_scope_total": len(inside),
            "out_of_scope_refused": sum(r["refused"] for r in outside),
            "out_of_scope_total": len(outside)}


def main():
    results = json.loads(RAG_RESULTS.read_text(encoding="utf-8"))
    in_scope_rows = results["evaluation"]["semantic, section chunks"]["rows"]
    out_scores = [retrieve(q, k=1)[0]["score"] for q in OUT_OF_SCOPE_QUESTIONS]
    evidence = choose_min_score(in_scope_rows, out_scores)
    assert evidence["gap"] > 0, "in-scope and out-of-scope top-1 scores overlap"
    assert evidence["chosen"] == MIN_SCORE, f"MIN_SCORE should be {evidence['chosen']}"
    results["min_score"] = {**evidence, "value": MIN_SCORE,
                            "out_of_scope": dict(zip(OUT_OF_SCOPE_QUESTIONS, out_scores))}
    print("MIN_SCORE evidence", evidence)
    results["prompt_demo"] = demonstrations()
    check = hallucination_check(EVALUATION_QUESTIONS)
    results["hallucination_check"] = check
    print({k: v for k, v in check.items() if k != "rows"})
    for row in results["prompt_demo"]["cases"]:
        print(row["case"], "->", row["answer"], f"({row['words']} words)")
    print("policy answer words", results["prompt_demo"]["policy_answer_words"])
    RAG_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
