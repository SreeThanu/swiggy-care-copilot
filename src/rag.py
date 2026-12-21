"""Part D: chunking, embedding, storing and retrieving the care policies.

Run from the repository root:
    python -m src.rag
It reads data/raw/policies.md, writes the chunk stores to data/processed/ and
the evaluation numbers to models/rag_results.json, which
python -m src.part_d_reports turns into docs/rag_report.md.
"""
import json
import re

from src.config import POLICIES_RAW, RAG_RESULTS

FIXED_CHUNK_SIZE = 200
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
    RAG_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
