"""Part D: writes docs/rag_report.md.

Run from the repository root (after python -m src.rag):
    python -m src.part_d_reports
Every number comes from models/rag_results.json, which src.rag writes from
its own run. Sections whose results do not exist yet are left out.
"""
import json
import re

import pandas as pd

from src.config import RAG_REPORT, RAG_RESULTS, SECTION_STORE
from src.reporting import markdown_table


def load_json(path):
    """Return the parsed JSON file, or an empty dict when it does not exist yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def one_line(text):
    """Text on one line, with newlines shown as a visible marker."""
    return text.replace("\n\n", " ⏎ ").replace("\n", " ⏎ ")


# ------------------------------------------------------------------ chunking
def broken_example_lines(example):
    start, end = example["edges"]["start_word"], example["edges"]["end_word"]
    policies = example["policy_ids"]
    lines = [
        f"**{example['chunk_id']}** (characters {example['start']}-{example['end']}, overlaps "
        f"{', '.join(policies)}):",
        "",
        f"> {one_line(example['text'])}",
        "",
        f"- It **begins mid-word** with \"{start['fragment']}\", the end of \"{start['word']}\". "
        f"The start of that sentence, \"{example['opening_sentence_in_previous_chunk']}\", is in "
        "the previous chunk, so this chunk opens on a word fragment and a sentence with no "
        "subject.",
        f"- It **ends mid-word** with \"{end['fragment']}\", the start of \"{end['word']}\"; the "
        f"rest of that sentence, \"{example['closing_sentence_in_next_chunk']}\", is in the next "
        "chunk, so the chunk's last sentence is unfinished.",
    ]
    if len(policies) > 1:
        lines.append(f"- It also spans two policies (the end of {policies[0]} and the start of "
                     f"{policies[-1]}), so its one vector mixes two unrelated topics.")
    first_sentence = re.split(r"(?<=[.!?])\s", example["text"], maxsplit=1)[0]
    last_fragment = re.split(r"(?<=[.!?])\s+|\n", example["text"])[-1]
    lines += [
        f"- **What that does to meaning:** read alone, the chunk's first sentence says "
        f"\"{one_line(first_sentence)}\" without its opening \"{example['opening_sentence_in_previous_chunk']}\", "
        f"and its last sentence \"{last_fragment}\" never reaches \"{example['closing_sentence_in_next_chunk']}\". "
        "A rule quoted from it is missing its subject, condition or outcome, and the missing "
        "half is not in the context to correct it.",
        "",
    ]
    return lines


def chunking_section(rag):
    sections = pd.DataFrame(rag["section_chunks"]).set_index("chunk_id")
    sections["characters"] = sections["end"] - sections["start"]
    fixed = pd.DataFrame(rag["fixed_chunks"]).set_index("chunk_id")
    fixed["policies overlapped"] = fixed["policy_ids"].map(", ".join)
    lines = [
        "## 1. Chunking",
        "",
        "Two chunkers in `src/rag.py`:",
        "",
        "- `section_chunks`: one chunk per policy section, split at each `## Pxx - Title` "
        "heading, keeping the policy ID, title and the section's original text.",
        f"- `fixed_chunks`: the whole handbook ({rag['handbook_characters']:,} characters, "
        f"including the `# Care Policy Handbook` title) cut every {rag['fixed_chunk_size']} "
        "characters, ignoring words, sentences and sections.",
        "",
        markdown_table(pd.DataFrame({"chunks": {"section chunker": len(sections),
                                                "fixed-size chunker": len(fixed)}}),
                       index_label="chunker"),
        "",
        markdown_table(sections[["title", "characters"]], index_label="section chunk"),
        "",
        markdown_table(fixed[["start", "end", "policies overlapped"]], index_label="fixed chunk"),
        "",
        "### Three fixed-size chunks that cut words and sentences",
        "",
        "Newlines are shown as ⏎.",
        "",
    ]
    for example in rag["broken_examples"]:
        lines += broken_example_lines(example)
    return lines


# ---------------------------------------------------------------- embeddings
def embeddings_section(rag):
    shapes, check = rag["embeddings"], rag["cosine_check"]
    return [
        "## 2. Embeddings and cosine similarity",
        "",
        "Both chunk sets are embedded with `all-MiniLM-L6-v2` through `src/embeddings.py` (the "
        "same CPU setup as Part C); the code asserts 384 columns: section chunks "
        f"{shapes['section_shape']}, fixed-size chunks {shapes['fixed_shape']}.",
        "",
        "`cosine_sim(a, b)` in `src/rag.py` computes a . b / (|a| |b|) from `np.dot` and the "
        "square roots of each vector's dot product with itself. It was checked against "
        "`sklearn.metrics.pairwise.cosine_similarity` on every (section chunk, fixed chunk) "
        f"pair: **{check['pairs']} pairs, largest absolute difference "
        f"{check['max_abs_difference']:.2e}**"
        + (", within the required 1e-6." if check["max_abs_difference"] < 1e-6 else
           ", which is NOT within 1e-6.")
        + " The tiny difference is floating-point rounding: `cosine_sim` works in float64 while "
          "scikit-learn keeps the embeddings' float32.",
        "",
    ]


# --------------------------------------------------------------------- store
def store_section(rag):
    store = rag["store"]
    example = pd.DataFrame(store["example_results"]).set_index("chunk_id")
    example.index.name = None
    return [
        "## 3. Store and retrieve",
        "",
        f"The section-chunk store is `{store['section_store']}` ({store['entries']} entries), a "
        "plain JSON Lines file: one line per chunk with the fields "
        + ", ".join(f"`{f}`" for f in store["fields"])
        + " (the chunk ID, the original section text and its 384-number vector, plus "
          f"metadata). The fixed-size chunks are stored the same way in `{store['fixed_store']}`. "
          "No vector database is used; the code checks that the vectors read back from the file "
          "equal the ones written.",
        "",
        "`retrieve(query, k=3, store=...)` embeds the query with the same MiniLM model, scores "
        "every stored chunk with `cosine_sim` and returns the top k chunk IDs, texts and scores "
        f"in descending order. Example, `retrieve(\"{store['example_query']}\")`:",
        "",
        markdown_table(example, index_label="rank / chunk", decimals=4),
        "",
    ]


# ---------------------------------------------------------------- evaluation
SEMANTIC_SECTIONS = "semantic, section chunks"
SEMANTIC_FIXED = "semantic, fixed-size chunks"
KEYWORD = "keyword baseline, section chunks"


def quoted(words):
    return ", ".join(f"\"{w}\"" for w in words)


def top1_label(row, method):
    mark = "hit" if row["hit1"] else "miss"
    if row["top1"] is None:
        return "no chunk matched (miss)"
    if method == SEMANTIC_FIXED:
        return f"{row['top1']} ({', '.join(row['top1_policies'])}) {row['top1_score']:.3f} ({mark})"
    if method == KEYWORD:
        count = int(row["top1_score"])
        return (f"{row['top1']} ({count} word{'s' if count != 1 else ''}: "
                f"{', '.join(row['matched_words'])}) ({mark})")
    return f"{row['top1']} {row['top1_score']:.3f} ({mark})"


def semantic_failure_reason(row, method, rag):
    failure, titles, gaps = row["failure"], rag["titles"], rag["vocabulary_gaps"][row["correct"]]
    retrieved = ", ".join(f"{p} ({titles[p]})" for p in row["top1_policies"])
    rank = (f"the correct policy is ranked {row['correct_rank']}" if row["correct_rank"]
            else "the correct policy is not in the top 3")
    if failure["shared_with_top1"] and not failure["shared_with_correct"]:
        reason = (f"the question shares {quoted(failure['shared_with_top1'])} with {retrieved} but "
                  f"no content word with {row['correct']}, which says \"{gaps['policy_wording']}\" "
                  f"where the question says \"{gaps['question_wording']}\"; the embedding follows "
                  "the shared words")
    elif not failure["shared_with_top1"] and not failure["shared_with_correct"]:
        reason = (f"no question content word appears in either chunk, so the match rests on general "
                  f"meaning: \"{gaps['question_wording']}\" reads as a general complaint, which sits "
                  f"closer to {retrieved} than to {row['correct']}'s \"{gaps['policy_wording']}\"")
    else:
        reason = (f"the question shares {quoted(failure['shared_with_top1'])} with {retrieved} as "
                  f"well as {quoted(failure['shared_with_correct'])} with {row['correct']}")
    if method == SEMANTIC_FIXED and failure["words_cut_inside_correct"]:
        reason += (f"; and {row['correct']} is split across "
                   f"{', '.join(failure['fixed_chunks_covering_correct'])} with "
                   f"{quoted(failure['words_cut_inside_correct'])} cut in two, so no single chunk "
                   "holds the whole rule")
    return f"- **Q{row['number']} ({method})**: top-1 {row['top1']}; {rank}. Likely reason: {reason}."


def evaluation_section(rag):
    evaluation = rag["evaluation"]
    methods = [SEMANTIC_SECTIONS, SEMANTIC_FIXED, KEYWORD]
    summary = pd.DataFrame({
        method: {"hit@1": f"{evaluation[method]['hit1']}/12",
                 "hit@1 %": 100 * evaluation[method]["hit1"] / evaluation[method]["questions"],
                 "hit@3": f"{evaluation[method]['hit3']}/12",
                 "hit@3 %": 100 * evaluation[method]["hit3"] / evaluation[method]["questions"]}
        for method in methods}).T
    for number, row in enumerate(evaluation[SEMANTIC_SECTIONS]["rows"], start=1):
        for method in methods:
            evaluation[method]["rows"][number - 1]["number"] = number
    per_question = pd.DataFrame({
        "question": [r["question"] for r in evaluation[SEMANTIC_SECTIONS]["rows"]],
        "correct": [r["correct"] for r in evaluation[SEMANTIC_SECTIONS]["rows"]],
        **{f"top-1: {method}": [top1_label(r, method) for r in evaluation[method]["rows"]]
           for method in methods},
    }, index=range(1, 13))

    keyword_rows = evaluation[KEYWORD]["rows"]
    semantic_rows = evaluation[SEMANTIC_SECTIONS]["rows"]
    gap_lines = []
    for keyword_row, semantic_row in zip(keyword_rows, semantic_rows):
        if not keyword_row["hit1"] and semantic_row["hit1"]:
            gap = rag["vocabulary_gaps"][keyword_row["correct"]]
            found = (f"matched only {quoted(keyword_row['matched_words'])} and ranked "
                     f"{keyword_row['top1']} first" if keyword_row["top1"]
                     else "matched no chunk at all")
            gap_lines.append(
                f"- **Q{keyword_row['number']}** ({keyword_row['correct']}): question says "
                f"\"{gap['question_wording']}\", policy says \"{gap['policy_wording']}\"; the "
                f"keyword baseline {found}.")
    failure_lines = [semantic_failure_reason(row, method, rag)
                     for method in [SEMANTIC_SECTIONS, SEMANTIC_FIXED]
                     for row in evaluation[method]["rows"] if not row["hit1"]]
    return [
        "## 4. Retrieval evaluation",
        "",
        "Twelve labelled in-scope questions. hit@1: the correct policy is the top result; hit@3: "
        "it is among the top three. A fixed-size chunk counts as correct when it overlaps the "
        "correct policy section's text. The keyword baseline (`keyword_retrieve`) scores each "
        "section chunk by how many of the question's distinct words it contains, after "
        "lowercasing and removing scikit-learn's English stop words; ties keep handbook order "
        "and a chunk with no matching word is not returned.",
        "",
        markdown_table(summary, index_label="method", decimals=1),
        "",
        "Every question with the top-1 result of each method (cosine score for the semantic "
        "methods; matched words for the keyword baseline):",
        "",
        markdown_table(per_question, index_label="#"),
        "",
        "### Where the keyword baseline fails and semantic retrieval succeeds",
        "",
        "Semantic retrieval here is the section-chunk method. The vocabulary gap for each "
        "(question wording against policy wording; the code checks that the question-side "
        "words really are absent from the policy):",
        "",
        *gap_lines,
        "",
        "### Where semantic retrieval fails",
        "",
        *failure_lines,
        "",
    ]


# ------------------------------------------------------------ prompt and LLM
def prompt_section(rag):
    demo, evidence = rag["prompt_demo"], rag["min_score"]
    cases = pd.DataFrame(demo["cases"]).set_index("case")
    cases.index.name = None
    longest = max(demo["policy_answer_words"].values())
    longest_ids = sorted(p for p, w in demo["policy_answer_words"].items() if w == longest)
    lines = [
        "## 5. Prompt, mock LLM and answer",
        "",
        "`build_prompt(query, chunks, history)` in `src/llm.py` fills the static template in "
        "`prompts/system_prompt.md` (sections **Goal, Context, Constraint, Format, Example**, then "
        "the conversation history and the question). Every context chunk is a (source tag, text) "
        "pair written as one line `[TAG] text`; the tag is a policy ID such as `P05`, or `MEMORY` "
        "for remembered facts in Part E. When the context is not sufficient the Context section "
        "is the single word `INSUFFICIENT`. The prompt `answer(\"How long does a card refund "
        "take?\")` sends:",
        "",
        "```text",
        demo["example_prompt"].rstrip(),
        "```",
        "",
        "`mock_llm(prompt)` is plain deterministic Python with no network access. It reads only "
        "the Context section and answers from the **first** chunk alone: that chunk's text, "
        f"shortened to whole sentences only if needed so the answer stays under "
        f"{demo['max_answer_words']} words, followed by the chunk's tag in square brackets. "
        "Whatever chunk comes first decides the answer, which is what Part E relies on:",
        "",
        markdown_table(cases[["first_context_line", "answer", "words", "deterministic"]],
                       index_label="case"),
        "",
        f"Answered from each of the 12 policy sections, the longest answer is {longest} words "
        f"({', '.join(longest_ids)}), so every policy answer fits the under-"
        f"{demo['max_answer_words']}-word limit without cutting.",
        "",
        "### Choosing MIN_SCORE",
        "",
        "`answer(query)` retrieves the top 3 section chunks and marks the context sufficient only "
        "when the top-1 cosine score is at least `MIN_SCORE`. The evidence, from the top-1 scores "
        "of section 4 and the three out-of-scope questions of section 6:",
        "",
        f"- lowest top-1 score among in-scope questions whose top-1 chunk is the correct policy: "
        f"**{evidence['lowest_correct_in_scope']:.4f}**",
        f"- highest top-1 score among the three out-of-scope questions: "
        f"**{evidence['highest_out_of_scope']:.4f}**",
        f"- gap between them: {evidence['gap']:.4f}; midpoint {evidence['midpoint']:.4f}",
        "",
        f"`MIN_SCORE = {evidence['value']}` is that midpoint rounded to two decimals, so it sits "
        "as far as possible from both groups; `src/llm.py` recomputes it on every run and asserts "
        "the constant matches. Limitation: the threshold was chosen on the same 15 questions it "
        "is evaluated on, so its margin on new questions is likely smaller than shown here.",
        "",
    ]
    return lines


# ------------------------------------------------------- hallucination check
def hallucination_section(rag):
    check, min_score = rag["hallucination_check"], rag["min_score"]["value"]
    table = pd.DataFrame(check["rows"])
    table.index = range(1, len(table) + 1)
    table["top1_score"] = table["top1_score"].map(lambda v: f"{v:.4f}")
    table["sufficient"] = table["refused"].map(lambda r: "no (refused)" if r else "yes")
    table["result"] = table["correct"].map(lambda c: "correct" if c else "WRONG")
    table["answer"] = table["answer"].map(lambda a: a if len(a) <= 70 else a[:67] + "...")
    wrong = [r for r in check["rows"] if r["scope"] == "in-scope" and not r["correct"]]
    lines = [
        "## 6. Hallucination check",
        "",
        f"`answer` on the 12 in-scope and 3 out-of-scope questions, with the single "
        f"`MIN_SCORE = {min_score}` applied to all 15 (evidence in section 5):",
        "",
        markdown_table(table[["query", "scope", "expected", "top1", "top1_score", "sufficient",
                              "answer", "result"]], index_label="#"),
        "",
        f"- In-scope questions answered with the correct policy ID: "
        f"**{check['in_scope_correct_policy']} of {check['in_scope_total']}**.",
        f"- In-scope questions wrongly refused by MIN_SCORE: **{check['in_scope_wrongly_refused']} "
        f"of {check['in_scope_total']}**.",
        f"- Out-of-scope questions correctly refused with exactly \"No policy found for this "
        f"question.\": **{check['out_of_scope_refused']} of {check['out_of_scope_total']}**.",
    ]
    if wrong:
        lines.append(
            f"- {check['in_scope_wrong_policy']} in-scope "
            f"question{'s are' if len(wrong) != 1 else ' is'} answered but cite the wrong policy ("
            + "; ".join(f"\"{r['query']}\" cites {r['cited']} instead of {r['expected']}"
                        for r in wrong)
            + "). These are the retrieval misses of section 4: their top-1 score clears "
              "MIN_SCORE, so the threshold cannot catch them. A score threshold separates "
              "in-scope from out-of-scope questions; it does not check that the top chunk is "
              "the right policy.")
    lines.append("")
    return lines


# ---------------------------------------------------------- RAG vs training
def rag_versus_finetuning_section(rag):
    store_lines = SECTION_STORE.read_text(encoding="utf-8").splitlines()
    p01 = next(e for e in map(json.loads, store_lines) if e["chunk_id"] == "P01")
    limits = sorted({int(m) for m in re.findall(r"(\d+) minutes or more", p01["text"])})
    limit_text = " and ".join(f"{m}-minute" for m in limits)
    return [
        "## 7. RAG versus fine-tuning",
        "",
        f"1. Care policies change: if the P01 delay limits ({limit_text}) or credit amounts move, "
        "only `policies.md` has to be edited and `python -m src.rag` re-run to re-embed its "
        f"{len(rag['section_chunks'])} sections.",
        "2. A fine-tuned model would hold the old limits inside its weights and keep quoting them "
        "until it is retrained, re-evaluated and redeployed, and nothing shows which rule it used.",
        "3. Retrieval quotes the current text and cites its policy ID, so every answer can be "
        "checked against the handbook line it came from.",
        "4. Retraining needs many labelled question-answer pairs per policy; retrieval needs none, "
        "only the handbook itself.",
        "5. Retrieval can also refuse: when no section scores above MIN_SCORE it says so instead "
        "of inventing a rule, which a fine-tuned generator does not do by default.",
        "6. A trained model is the better tool for refund-risk prediction (Part B): the answer is "
        "a probability learned from patterns across thousands of past orders, not a sentence any "
        "document contains.",
        "7. The same holds for ticket routing (Part C): mapping free text to a ticket category "
        "is learned from labelled tickets, and there is no handbook passage to retrieve for it.",
        "8. So the project uses retrieval for rules that change and trained models for "
        "predictions learned from data.",
        "",
    ]


# ---------------------------------------------------------------------- main
def rag_report(rag):
    lines = ["# RAG report (Part D)", "",
             "Written by `python -m src.part_d_reports` from the output of "
             "`python -m src.rag`.", ""]
    if "section_chunks" in rag:
        lines += chunking_section(rag)
    if "cosine_check" in rag:
        lines += embeddings_section(rag)
    if "store" in rag:
        lines += store_section(rag)
    if "evaluation" in rag:
        lines += evaluation_section(rag)
    if "prompt_demo" in rag and "min_score" in rag:
        lines += prompt_section(rag)
    if "hallucination_check" in rag:
        lines += hallucination_section(rag)
    if "section_chunks" in rag and SECTION_STORE.exists():
        lines += rag_versus_finetuning_section(rag)
    return "\n".join(lines).rstrip() + "\n"


def main():
    RAG_REPORT.write_text(rag_report(load_json(RAG_RESULTS)), encoding="utf-8")
    print(f"wrote {RAG_REPORT.name}")


if __name__ == "__main__":
    main()
