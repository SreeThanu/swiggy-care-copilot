"""Part D acceptance checks: every criterion in the brief as an assertion.

Run from the repository root (after the Part D commands in README):
    python -m src.check_part_d
Prints PASS or FAIL for each check and exits with status 1 if any fail.
"""
import json
import socket
from unittest import mock

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from src import part_d_reports
from src.check_part_b import check_requirements_pinned
from src.config import FIXED_STORE, PROJECT_ROOT, RAG_REPORT, RAG_RESULTS, SECTION_STORE
from src.llm import (
    MIN_SCORE, NO_POLICY_ANSWER, OUT_OF_SCOPE_QUESTIONS, answer, build_prompt, choose_min_score,
    cited_tag, mock_llm, prompt_section,
)
from src.rag import (
    EVALUATION_QUESTIONS, FIXED_CHUNK_SIZE, cosine_sim, fixed_chunks, load_store, read_policies,
    retrieve, section_chunks,
)

PROMPT_SECTIONS = ["Goal", "Context", "Constraint", "Format", "Example"]
METHODS = ["semantic, section chunks", "semantic, fixed-size chunks",
           "keyword baseline, section chunks"]


def load_state():
    handbook = read_policies()
    sections = section_chunks(handbook)
    return {"handbook": handbook, "sections": sections,
            "fixed": fixed_chunks(handbook, sections=sections),
            "results": part_d_reports.load_json(RAG_RESULTS),
            "report": RAG_REPORT.read_text(encoding="utf-8")}


# --------------------------------------------------------------- the checks
def check_section_chunker(s):
    ids = [c["policy_id"] for c in s["sections"]]
    assert len(s["sections"]) == 12, len(s["sections"])
    assert ids == [f"P{n:02d}" for n in range(1, 13)], ids
    for chunk in s["sections"]:
        assert chunk["text"].startswith(f"## {chunk['policy_id']} - "), chunk["chunk_id"]


def check_fixed_chunker(s):
    fixed, handbook = s["fixed"], s["handbook"]
    assert "".join(c["text"] for c in fixed) == handbook, "fixed chunks do not rebuild the handbook"
    assert all(len(c["text"]) == FIXED_CHUNK_SIZE for c in fixed[:-1]) and FIXED_CHUNK_SIZE == 200
    assert f"| fixed-size chunker | {len(fixed)} |" in s["report"], "fixed chunk count not reported"


def check_mid_word_examples_real(s):
    handbook, examples = s["handbook"], s["results"]["broken_examples"]
    assert len(examples) == 3
    for example in examples:
        start, end = example["start"], example["end"]
        assert handbook[start:end] == example["text"], example["chunk_id"]
        cut_start = start > 0 and handbook[start - 1].isalpha() and handbook[start].isalpha()
        cut_end = end < len(handbook) and handbook[end - 1].isalpha() and handbook[end].isalpha()
        assert cut_start or cut_end, f"{example['chunk_id']} does not cut a word"
        assert example["chunk_id"] in s["report"]


def check_embeddings_384(s):
    for path in (SECTION_STORE, FIXED_STORE):
        _, matrix = load_store(path)
        assert matrix.shape[1] == 384, (path.name, matrix.shape)
    assert s["results"]["embeddings"]["section_shape"] == [12, 384]


def check_cosine_sim(s):
    _, sections = load_store(SECTION_STORE)
    _, fixed = load_store(FIXED_STORE)
    differences = [abs(cosine_sim(a, b) - cosine_similarity(a[None], b[None])[0, 0])
                   for a in sections for b in fixed]
    assert len(differences) >= 20 and max(differences) < 1e-6, max(differences)
    reported = s["results"]["cosine_check"]["max_abs_difference"]
    assert f"{reported:.2e}" in s["report"], "largest difference not in report"


def check_store_files(s):
    for line in SECTION_STORE.read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        assert {"chunk_id", "text", "vector"} <= set(entry) and len(entry["vector"]) == 384
    entries, _ = load_store(SECTION_STORE)
    assert [e["text"] for e in entries] == [c["text"] for c in s["sections"]], "store text differs"


def check_retrieve_sorted(s):
    for question, _ in EVALUATION_QUESTIONS + [(q, None) for q in OUT_OF_SCOPE_QUESTIONS]:
        results = retrieve(question, k=3)
        scores = [r["score"] for r in results]
        assert len(results) == 3 and scores == sorted(scores, reverse=True), question
        assert all({"chunk_id", "text", "score"} <= set(r) for r in results)


def check_evaluation_complete(s):
    evaluation = s["results"]["evaluation"]
    spans = {c["policy_id"]: (c["start"], c["end"]) for c in s["sections"]}
    fixed_spans = {c["chunk_id"]: (c["start"], c["end"]) for c in s["fixed"]}
    live = [retrieve(q, k=3)[0]["chunk_id"] for q, _ in EVALUATION_QUESTIONS]
    assert live == [r["top1"] for r in evaluation[METHODS[0]]["rows"]], "stored top-1 is stale"
    for method in METHODS:
        rows = evaluation[method]["rows"]
        assert len(rows) == 12 and [r["question"] for r in rows] == [q for q, _ in EVALUATION_QUESTIONS]
        hits1 = hits3 = 0
        for row in rows:
            def correct(chunk_id, policy=row["correct"]):
                if method == METHODS[1]:
                    a, b = fixed_spans[chunk_id]
                    return a < spans[policy][1] and spans[policy][0] < b
                return chunk_id == policy
            hits1 += bool(row["top3"]) and correct(row["top3"][0])
            hits3 += any(correct(c) for c in row["top3"])
        assert (hits1, hits3) == (evaluation[method]["hit1"], evaluation[method]["hit3"]), method
        assert f"| {method} | {hits1}/12 |" in s["report"], f"{method} hit counts not in report"


def check_prompt_sections(s):
    prompt = build_prompt("How long does a card refund take?",
                          [("P02", "Card refunds take 5 to 7 business days.")], [])
    for name in PROMPT_SECTIONS:
        assert f"## {name}\n" in prompt, name
    assert prompt_section(prompt, "Context").startswith("[P02] ")
    example = prompt_section(prompt, "Example")
    assert example.count("Question:") >= 2 and "[P02]" in example and NO_POLICY_ANSWER in example
    assert (PROJECT_ROOT / "prompts" / "system_prompt.md").read_text(encoding="utf-8").count("## ") >= 7


def check_mock_llm_deterministic_offline(s):
    def refuse(*args, **kwargs):
        raise AssertionError("mock_llm tried to open a network connection")
    prompts = [build_prompt("q", [("P05", "Money is reversed within 48 hours.")]),
               build_prompt("q", [("MEMORY", "Key facts: order ORD000266."), ("P01", "x")]),
               build_prompt("q", [], sufficient=False)]
    with mock.patch.object(socket.socket, "connect", refuse), \
            mock.patch.object(socket, "create_connection", refuse):
        replies = [mock_llm(p) for p in prompts]
        assert replies == [mock_llm(p) for p in prompts], "mock_llm is not deterministic"
    assert replies[0].endswith("[P05]") and replies[1].endswith("[MEMORY]")
    assert replies[2] == NO_POLICY_ANSWER


def check_answers_under_80_words(s):
    entries, _ = load_store(SECTION_STORE)
    long_text = " ".join(["This filler sentence says nothing useful at all."] * 20)
    for chunk in entries + [("P02", long_text)]:
        reply = mock_llm(build_prompt("policy", [chunk]))
        assert len(reply.split()) < 80, len(reply.split())


def check_min_score_and_refusals(s):
    rows = s["results"]["evaluation"][METHODS[0]]["rows"]
    out_scores = [retrieve(q, k=1)[0]["score"] for q in OUT_OF_SCOPE_QUESTIONS]
    assert choose_min_score(rows, out_scores)["chosen"] == MIN_SCORE
    for question in OUT_OF_SCOPE_QUESTIONS:
        assert answer(question) == NO_POLICY_ANSWER, question
    check = s["results"]["hallucination_check"]
    wrongly_refused = sum(answer(q) == NO_POLICY_ANSWER for q, _ in EVALUATION_QUESTIONS)
    assert wrongly_refused == check["in_scope_wrongly_refused"]
    assert f"wrongly refused by MIN_SCORE: **{wrongly_refused} of 12**" in s["report"]
    assert f"MIN_SCORE = {MIN_SCORE}" in s["report"]


def check_hallucination_report(s):
    check = s["results"]["hallucination_check"]
    assert len(check["rows"]) == 15
    correct = sum(cited_tag(answer(q)) == p for q, p in EVALUATION_QUESTIONS)
    assert correct == check["in_scope_correct_policy"]
    assert f"correct policy ID: **{correct} of 12**" in s["report"]
    assert "**3 of 3**" in s["report"]


def check_rag_versus_finetuning(s):
    section = s["report"].split("## 7. RAG versus fine-tuning", 1)[1].strip().splitlines()
    numbered = [line for line in section if line[:2].rstrip(".").isdigit()]
    assert 6 <= len(numbered) <= 10, len(numbered)
    assert "30-minute and 60-minute" in s["report"] and "Part B" in s["report"]


def check_report_written_by_code(s):
    assert s["report"] == part_d_reports.rag_report(s["results"]), \
        "rag_report.md differs from what the code writes"


def check_readme_commands(s):
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    commands = ["python -m src.check_part_c", "python -m src.rag", "python -m src.llm",
                "python -m src.part_d_reports", "python -m src.check_part_d"]
    positions = [readme.find(command) for command in commands]
    assert all(p >= 0 for p in positions) and positions == sorted(positions), "README order wrong"


CHECKS = [
    ("section chunker: exactly 12 chunks, each with its policy ID", check_section_chunker),
    ("fixed-size chunker: 200 characters, rebuilds the handbook, count reported", check_fixed_chunker),
    ("three mid-word examples are real handbook slices", check_mid_word_examples_real),
    ("both embedding matrices have 384 columns", check_embeddings_384),
    ("cosine_sim within 1e-6 of scikit-learn on >= 20 pairs; largest difference reported",
     check_cosine_sim),
    ("section store is a plain file with ID, original text and vector", check_store_files),
    ("retrieve returns top 3 sorted by descending score", check_retrieve_sorted),
    ("evaluation complete for 12 questions x 3 methods with correct hit counts",
     check_evaluation_complete),
    ("build_prompt has Goal, Context, Constraint, Format, Example; tagged context; 2 examples",
     check_prompt_sections),
    ("mock_llm deterministic, no network, first-chunk tag, exact refusal",
     check_mock_llm_deterministic_offline),
    ("mock_llm answers stay under 80 words", check_answers_under_80_words),
    ("single MIN_SCORE from evidence refuses all 3 out-of-scope; wrongly refused count reported",
     check_min_score_and_refusals),
    ("hallucination check: 15 top-1 scores, correct policy count, refusals reported",
     check_hallucination_report),
    ("RAG versus fine-tuning: 6 to 10 lines, names a trained-model task", check_rag_versus_finetuning),
    ("rag_report.md is exactly what the code writes", check_report_written_by_code),
    ("every third-party import pinned in requirements.txt", check_requirements_pinned),
    ("README reproduce commands in run order", check_readme_commands),
]


def main():
    state = load_state()
    failures = 0
    for number, (label, check) in enumerate(CHECKS, start=1):
        try:
            check(state)
            print(f"PASS {number:2d}. {label}")
        except AssertionError as error:
            failures += 1
            print(f"FAIL {number:2d}. {label}: {error}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} Part D checks passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
