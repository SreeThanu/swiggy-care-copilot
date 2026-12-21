"""Part C: writes docs/text_report.md.

Run from the repository root (after python -m src.text):
    python -m src.part_c_reports
Every number comes from models/text_results.json, which src.text writes from
its own run. Sections whose results do not exist yet are left out.
"""
import json

import pandas as pd

from src.config import TEXT_REPORT, TEXT_RESULTS
from src.reporting import markdown_table


def load_json(path):
    """Return the parsed JSON file, or an empty dict when it does not exist yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def code_list(items):
    return ", ".join(f"`{item}`" for item in items)


# ------------------------------------------------------------------ cleaning
def cleaning_section(text):
    examples = pd.DataFrame(text["examples"]).set_index("ticket_id")
    examples = pd.DataFrame({
        "original ticket": examples["ticket_text"],
        "clean_text": examples["clean"].map(" ".join),
        "preprocess": examples["preprocessed"].map(" ".join),
    })
    comparison = text["stem_versus_lemma"]
    chosen = comparison["chosen"]
    table = pd.DataFrame(comparison["table"]).set_index("word")
    table["corpus_forms_sharing_stem"] = table["corpus_forms_sharing_stem"].map(", ".join)
    table.columns = ["occurrences", "Porter stem (chosen)", "WordNet lemma",
                     "corpus words with the same stem"]

    merged_examples = "; ".join(", ".join(row["corpus_forms_sharing_stem"]) for row in chosen
                                if len(row["corpus_forms_sharing_stem"]) > 1)
    chosen_lines = []
    for row in chosen:
        others = [form for form in row["corpus_forms_sharing_stem"] if form != row["word"]]
        merge = (f"; stemming also maps {code_list(others)} to `{row['porter_stem']}`, so all "
                 "forms count as one feature, while the lemmatizer keeps them apart"
                 if others else "")
        chosen_lines.append(
            f"- **{row['word']}**: Porter stem `{row['porter_stem']}`, WordNet lemma "
            f"`{row['wordnet_lemma']}`{merge}.")

    return [
        "## 1. Text cleaning",
        "",
        "`clean_text(s)` in `src/text.py`, in this order: lowercase; remove order references "
        "(`order #ORD000123`, removed first so the hashtag and digit rules cannot split them), "
        "web addresses, user mentions and hashtags with regular expressions; remove punctuation "
        "and digits; split into word tokens. `preprocess(s)` then removes scikit-learn's "
        "built-in English stop words and applies **Porter stemming** (NLTK).",
        "",
        "Five tickets before and after cleaning (tokens joined by spaces):",
        "",
        markdown_table(examples, index_label="ticket"),
        "",
        "### Stemming versus lemmatization",
        "",
        "Three words from this corpus where the two techniques give different results "
        "(lemmatization is NLTK's `WordNetLemmatizer` with its default part of speech, as it "
        "would be used without a tagger):",
        "",
        *chosen_lines,
        "",
        "**Chosen: stemming.** Routing only needs to know which complaint a ticket is about, "
        "not to produce readable words. Stemming folds the inflections of a complaint word "
        f"({merged_examples}) into one feature, so a classifier sees more examples of each "
        "signal, while the lemmatizer without a part-of-speech tagger leaves forms such as "
        f"{code_list(row['word'] for row in chosen)} unchanged. Stemming is also deterministic, "
        "fast and needs no data download.",
        "",
        "The ten most frequent corpus words on which the two techniques disagree:",
        "",
        markdown_table(table, index_label="word"),
        "",
    ]


# ---------------------------------------------------------------------- main
def text_report(text):
    lines = ["# Text report (Part C)", "",
             "Written by `python -m src.part_c_reports` from the output of "
             "`python -m src.text`.", ""]
    if "examples" in text:
        lines += cleaning_section(text)
    return "\n".join(lines).rstrip() + "\n"


def main():
    text = load_json(TEXT_RESULTS)
    TEXT_REPORT.write_text(text_report(text), encoding="utf-8")
    print(f"wrote {TEXT_REPORT.name}")


if __name__ == "__main__":
    main()
