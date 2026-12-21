"""Part D: chunking, embedding, storing and retrieving the care policies.

Run from the repository root:
    python -m src.rag
It reads data/raw/policies.md, writes the chunk stores to data/processed/ and
the evaluation numbers to models/rag_results.json, which
python -m src.part_d_reports turns into docs/rag_report.md.
"""
import json
import math
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

from src.config import EMBEDDING_DIM, FIXED_STORE, POLICIES_RAW, RAG_RESULTS, SECTION_STORE
from src.embeddings import embed_texts

FIXED_CHUNK_SIZE = 200
RETRIEVE_EXAMPLE_QUERY = "How long does a UPI refund take?"
SECTION_HEADING = re.compile(r"^## (P\d{2}) - (.+)$", flags=re.MULTILINE)


# ------------------------------------------------------------------ chunking
def read_policies(path=POLICIES_RAW):
    """The policy handbook as one string."""
    return path.read_text(encoding="utf-8")


def section_chunks(handbook):
    """One chunk per policy section (P01 to P12).

    Each chunk keeps its policy ID, its title, the section's original text
    (heading line and body) and its character span in the handbook."""
    headings = list(SECTION_HEADING.finditer(handbook))
    chunks = []
    for position, heading in enumerate(headings):
        end = headings[position + 1].start() if position + 1 < len(headings) else len(handbook)
        original = handbook[heading.start():end].strip()
        chunks.append({
            "chunk_id": heading.group(1),
            "policy_id": heading.group(1),
            "title": heading.group(2).strip(),
            "text": original,
            "body": original.split("\n", 1)[1].strip(),
            "start": heading.start(),
            "end": heading.start() + len(original),
        })
    return chunks


def fixed_chunks(handbook, size=FIXED_CHUNK_SIZE, sections=None):
    """Cut the whole handbook into consecutive chunks of `size` characters
    (the last one may be shorter), ignoring words, sentences and sections.

    Each chunk records its character span and the policy IDs whose section
    text it overlaps, which is how a fixed chunk is judged correct."""
    sections = sections if sections is not None else section_chunks(handbook)
    chunks = []
    for number, start in enumerate(range(0, len(handbook), size)):
        end = min(start + size, len(handbook))
        overlapping = [s["policy_id"] for s in sections if s["start"] < end and start < s["end"]]
        chunks.append({"chunk_id": f"F{number:02d}", "text": handbook[start:end],
                       "start": start, "end": end, "policy_ids": overlapping})
    return chunks


def word_span(handbook, position):
    """Start and end of the word (letters and digits) containing `position`."""
    left = position
    while left > 0 and handbook[left - 1].isalnum():
        left -= 1
    right = position
    while right < len(handbook) and handbook[right].isalnum():
        right += 1
    return left, right


def chunk_edges(handbook, chunk):
    """How a fixed chunk's edges fall in the text.

    For each edge: whether it cuts a word (and the fragment kept versus the
    whole word) and whether it cuts a sentence (the edge is not at a
    sentence or section boundary)."""
    start, end = chunk["start"], chunk["end"]
    edges = {}
    if 0 < start < len(handbook) and handbook[start - 1].isalnum() and handbook[start].isalnum():
        left, right = word_span(handbook, start)
        edges["start_word"] = {"fragment": handbook[start:right], "word": handbook[left:right]}
    if 0 < end < len(handbook) and handbook[end - 1].isalnum() and handbook[end].isalnum():
        left, right = word_span(handbook, end - 1)
        edges["end_word"] = {"fragment": handbook[left:end], "word": handbook[left:right]}
    before_start = handbook[:start].rstrip()
    edges["starts_mid_sentence"] = bool(start > 0 and before_start and before_start[-1] not in ".!?:"
                                        and not handbook[:start].endswith("\n"))
    edges["ends_mid_sentence"] = bool(end < len(handbook) and handbook[:end].rstrip()[-1] not in ".!?"
                                      and not handbook[end:].startswith("\n"))
    return edges


def sentence_around(handbook, position):
    """The sentence a position falls in, split into the part before the
    position and the part after it."""
    starts = [m.end() for m in re.finditer(r"[.!?]\s+|\n", handbook[:position])]
    sentence_start = starts[-1] if starts else 0
    end_match = re.search(r"[.!?](\s|$)|\n", handbook[position:])
    sentence_end = position + (end_match.end() if end_match else len(handbook) - position)
    return handbook[sentence_start:position], handbook[position:sentence_end].rstrip()


def broken_chunk_examples(handbook, fixed, count=3):
    """The first `count` fixed chunks that cut a word at both ends, with the
    sentences they cut: what the previous chunk holds of the opening sentence
    and what the next chunk holds of the closing one."""
    examples = []
    for chunk in fixed:
        edges = chunk_edges(handbook, chunk)
        if "start_word" in edges and "end_word" in edges:
            opening_before, _ = sentence_around(handbook, chunk["start"])
            _, closing_after = sentence_around(handbook, chunk["end"])
            examples.append({**chunk, "edges": edges,
                             "opening_sentence_in_previous_chunk": opening_before.strip(),
                             "closing_sentence_in_next_chunk": closing_after.strip()})
        if len(examples) == count:
            break
    return examples


# ------------------------------------------------------ embeddings, cosine
def cosine_sim(a, b):
    """Cosine similarity from the dot product and the vector magnitudes:
    a . b / (|a| |b|). With a 2-D `b`, returns one score per row of b."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if b.ndim == 1:
        return float(np.dot(a, b) / (math.sqrt(np.dot(a, a)) * math.sqrt(np.dot(b, b))))
    return (b @ a) / (np.sqrt(np.einsum("ij,ij->i", b, b)) * math.sqrt(np.dot(a, a)))


def verify_cosine_sim(left_vectors, right_vectors):
    """Compare cosine_sim with sklearn's cosine_similarity on every pair of
    one left and one right vector; returns the pair count and largest
    absolute difference."""
    differences = [abs(cosine_sim(a, b) - float(cosine_similarity(a[None, :], b[None, :])[0, 0]))
                   for a in left_vectors for b in right_vectors]
    return {"pairs": len(differences), "max_abs_difference": float(max(differences))}


# ---------------------------------------------------------- store, retrieve
STORE_FIELDS = ("chunk_id", "policy_id", "title", "policy_ids", "start", "end", "text")


def write_store(chunks, vectors, path):
    """Persist chunks as JSON Lines, one entry per line with the chunk ID,
    its original text, its metadata and its 384-number vector."""
    with path.open("w", encoding="utf-8") as handle:
        for chunk, vector in zip(chunks, vectors):
            entry = {key: chunk[key] for key in STORE_FIELDS if key in chunk}
            entry["vector"] = [float(value) for value in vector]
            handle.write(json.dumps(entry) + "\n")


@lru_cache(maxsize=None)
def _load_store(path_text):
    entries = [json.loads(line) for line in Path(path_text).read_text(encoding="utf-8").splitlines()
               if line.strip()]
    return entries, np.array([entry["vector"] for entry in entries], dtype=np.float64)


def load_store(path=SECTION_STORE):
    """The entries of a store file and their vectors as one matrix (cached)."""
    return _load_store(str(path))


def retrieve(query, k=3, store=SECTION_STORE):
    """Embed the query with the same model, score every chunk in the store by
    cosine similarity and return the top k as dicts (chunk_id, policy_id,
    text, score), highest score first.

    `store` is a store file path (the section store by default) or a list of
    entries that each carry a "vector"."""
    if isinstance(store, (str, Path)):
        entries, matrix = load_store(store)
    else:
        entries = list(store)
        matrix = np.array([entry["vector"] for entry in entries], dtype=np.float64)
    scores = cosine_sim(embed_texts([query])[0], matrix)
    order = np.argsort(-scores, kind="stable")[:k]
    return [{"chunk_id": entries[i]["chunk_id"], "policy_id": entries[i].get("policy_id"),
             "policy_ids": entries[i].get("policy_ids", [entries[i].get("policy_id")]),
             "text": entries[i]["text"], "score": float(scores[i])} for i in order]


# ---------------------------------------------------- retrieval evaluation
EVALUATION_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
WORD = re.compile(r"[a-z0-9]+")

# How each question words its need versus how its policy words the rule:
# (question wording, policy wording). Hand-written, but check_vocabulary_gaps
# verifies that the question-side content words really are absent from the
# policy text, so a stated gap is always a real one.
VOCABULARY_GAPS = {
    "P01": ("food reached after an hour", "arrives 60 minutes or more after the promised ETA"),
    "P02": ("money back in my bank account", "refunds go back to the original payment method"),
    "P03": ("forgot to include", "missing or incorrect item"),
    "P04": ("soggy", "cold, stale, spilled or unhygienic food"),
    "P05": ("debited", "deducted"),
    "P06": ("3000 rupee order", "orders up to 2000 INR"),
    "P07": ("changed my mind", "cancelled free of charge within 60 seconds"),
    "P08": ("coupons", "promo code"),
    "P09": ("new SIM", "registered mobile number can be changed"),
    "P10": ("freezes", "freezing"),
    "P11": ("pay ... fee on small", "free delivery on orders above 199 INR"),
    "P12": ("nobody solved my issue for three days", "unresolved for 48 hours is escalated"),
}


def content_words(text):
    """Distinct lowercased words of a text with English stop words removed
    (scikit-learn's list, as in Part C)."""
    return sorted(set(WORD.findall(text.lower())) - ENGLISH_STOP_WORDS)


def keyword_retrieve(query, chunks, k=3):
    """Keyword baseline: score each chunk by how many of the query's content
    words it contains, return the top k (ties keep handbook order). Chunks
    that contain none of the words are not returned."""
    query_words = content_words(query)
    scored = []
    for position, chunk in enumerate(chunks):
        chunk_words = set(WORD.findall(chunk["text"].lower()))
        matched = [word for word in query_words if word in chunk_words]
        if matched:
            scored.append((-len(matched), position, chunk, matched))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [{"chunk_id": chunk["chunk_id"], "policy_ids": [chunk["policy_id"]],
             "score": -negative, "matched_words": matched}
            for negative, _, chunk, matched in scored[:k]]


def is_hit(result, correct_policy):
    """A result is correct when its chunk is, or overlaps, the correct policy section."""
    return correct_policy in result["policy_ids"]


def evaluate_method(name, retrieve_top3, questions=EVALUATION_QUESTIONS):
    """hit@1 and hit@3 of one retrieval method over the labelled questions."""
    rows = []
    for question, correct in questions:
        top = retrieve_top3(question)
        rows.append({
            "question": question, "correct": correct,
            "top1": top[0]["chunk_id"] if top else None,
            "top1_policies": top[0]["policy_ids"] if top else [],
            "top1_score": top[0]["score"] if top else 0,
            "top3": [r["chunk_id"] for r in top],
            "hit1": bool(top) and is_hit(top[0], correct),
            "hit3": any(is_hit(r, correct) for r in top),
            "correct_rank": next((i + 1 for i, r in enumerate(top) if is_hit(r, correct)), None),
            "matched_words": top[0].get("matched_words") if top else [],
        })
    hits1 = sum(r["hit1"] for r in rows)
    hits3 = sum(r["hit3"] for r in rows)
    return {"method": name, "rows": rows, "hit1": hits1, "hit3": hits3, "questions": len(rows)}


def check_vocabulary_gaps(sections, gaps=VOCABULARY_GAPS):
    """Assert that no content word of each question-side phrase occurs in its
    policy's section text."""
    text_by_policy = {s["policy_id"]: set(WORD.findall(s["text"].lower())) for s in sections}
    for policy, (question_phrase, _) in gaps.items():
        overlap = [w for w in content_words(question_phrase) if w in text_by_policy[policy]]
        assert not overlap, f"{policy}: {overlap} do occur in the policy text"


def failure_details(question, correct, top_chunk_text, sections, fixed, handbook):
    """Data for explaining a miss: query words shared with the wrongly ranked
    first chunk, query words missing from the correct policy, and words cut
    by the fixed chunks that cover the correct policy."""
    section = next(s for s in sections if s["policy_id"] == correct)
    query = content_words(question)
    top_words = set(WORD.findall(top_chunk_text.lower()))
    correct_words = set(WORD.findall(section["text"].lower()))
    covering = [c for c in fixed if correct in c["policy_ids"]]
    cuts = []
    for chunk in covering:
        edges = chunk_edges(handbook, chunk)
        if "end_word" in edges and chunk["end"] < section["end"]:
            cuts.append(edges["end_word"]["word"])
    return {"shared_with_top1": [w for w in query if w in top_words],
            "shared_with_correct": [w for w in query if w in correct_words],
            "fixed_chunks_covering_correct": [c["chunk_id"] for c in covering],
            "words_cut_inside_correct": cuts}


def main():
    handbook = read_policies()
    sections = section_chunks(handbook)
    fixed = fixed_chunks(handbook, sections=sections)
    print(f"{len(sections)} section chunks, {len(fixed)} fixed-size chunks")

    results = {
        "handbook_characters": len(handbook),
        "fixed_chunk_size": FIXED_CHUNK_SIZE,
        "section_chunks": [{k: c[k] for k in ("chunk_id", "title", "start", "end")} for c in sections],
        "fixed_chunks": [{k: c[k] for k in ("chunk_id", "start", "end", "policy_ids")} for c in fixed],
        "broken_examples": broken_chunk_examples(handbook, fixed),
    }
    for example in results["broken_examples"]:
        print(example["chunk_id"], example["edges"]["start_word"], example["edges"]["end_word"])

    # Task 2: embeddings and cosine similarity
    section_vectors = embed_texts([c["text"] for c in sections])
    fixed_vectors = embed_texts([c["text"] for c in fixed])
    assert section_vectors.shape[1] == EMBEDDING_DIM and fixed_vectors.shape[1] == EMBEDDING_DIM, \
        "embedding matrices must have 384 columns"
    results["embeddings"] = {"section_shape": list(section_vectors.shape),
                             "fixed_shape": list(fixed_vectors.shape)}
    results["cosine_check"] = verify_cosine_sim(section_vectors, fixed_vectors)
    assert results["cosine_check"]["pairs"] >= 20 and results["cosine_check"]["max_abs_difference"] < 1e-6
    print("embeddings", results["embeddings"], "cosine check", results["cosine_check"])

    # Task 3: persist the stores and retrieve from the section store file
    write_store(sections, section_vectors, SECTION_STORE)
    write_store(fixed, fixed_vectors, FIXED_STORE)
    _load_store.cache_clear()
    stored_entries, stored_matrix = load_store(SECTION_STORE)
    assert [e["chunk_id"] for e in stored_entries] == [c["chunk_id"] for c in sections]
    assert np.array_equal(stored_matrix, section_vectors.astype(np.float64)), "vectors changed on disk"
    example = retrieve(RETRIEVE_EXAMPLE_QUERY, k=3)
    results["store"] = {
        "section_store": SECTION_STORE.relative_to(SECTION_STORE.parents[2]).as_posix(),
        "fixed_store": FIXED_STORE.relative_to(FIXED_STORE.parents[2]).as_posix(),
        "entries": len(stored_entries),
        "fields": list(json.loads(SECTION_STORE.read_text(encoding="utf-8").splitlines()[0])),
        "example_query": RETRIEVE_EXAMPLE_QUERY,
        "example_results": [{k: r[k] for k in ("chunk_id", "score")} for r in example],
    }
    print("retrieve example", results["store"]["example_results"])

    # Task 4: evaluate retrieval for both chunkers and the keyword baseline
    methods = [
        evaluate_method("semantic, section chunks", lambda q: retrieve(q, 3, SECTION_STORE)),
        evaluate_method("semantic, fixed-size chunks", lambda q: retrieve(q, 3, FIXED_STORE)),
        evaluate_method("keyword baseline, section chunks", lambda q: keyword_retrieve(q, sections, 3)),
    ]
    check_vocabulary_gaps(sections)
    texts = {c["chunk_id"]: c["text"] for c in sections + fixed}
    for method in methods:
        for row in method["rows"]:
            if not row["hit1"]:
                row["failure"] = failure_details(row["question"], row["correct"],
                                                 texts.get(row["top1"], ""), sections, fixed, handbook)
    results["evaluation"] = {method["method"]: method for method in methods}
    results["vocabulary_gaps"] = {policy: {"question_wording": q, "policy_wording": p}
                                  for policy, (q, p) in VOCABULARY_GAPS.items()}
    results["titles"] = {s["policy_id"]: s["title"] for s in sections}
    for method in methods:
        print(f"{method['method']}: hit@1 {method['hit1']}/12, hit@3 {method['hit3']}/12")
        for row in method["rows"]:
            if not row["hit1"]:
                print("   miss", row["correct"], "->", row["top1"], row["top3"], row["matched_words"],
                      round(row["top1_score"], 3), "|", row["question"])
    RAG_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
