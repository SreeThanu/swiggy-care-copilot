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
    RAG_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
