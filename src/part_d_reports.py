"""Part D: writes docs/rag_report.md.

Run from the repository root (after python -m src.rag):
    python -m src.part_d_reports
Every number comes from models/rag_results.json, which src.rag writes from
its own run. Sections whose results do not exist yet are left out.
"""
import json
import re

import pandas as pd

from src.config import RAG_REPORT, RAG_RESULTS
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
    return "\n".join(lines).rstrip() + "\n"


def main():
    RAG_REPORT.write_text(rag_report(load_json(RAG_RESULTS)), encoding="utf-8")
    print(f"wrote {RAG_REPORT.name}")


if __name__ == "__main__":
    main()
