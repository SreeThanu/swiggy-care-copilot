"""Part C: ticket text cleaning, vectorising and classification.

Run from the repository root:
    python -m src.text
It reads data/raw/tickets.csv and writes models/text_results.json, which
python -m src.part_c_reports turns into docs/text_report.md.
"""
import json
import re
from collections import Counter

import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.config import TEXT_RESULTS, TICKETS_RAW

# Regular expressions for clean_text. Order references go first, before the
# hashtag and digit rules could break "order #ORD000123" into pieces.
ORDER_REFERENCE = re.compile(r"\border\s*#\s*ord\d+|#?\bord\d{6}\b")
WEB_ADDRESS = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#\w+")
NON_LETTERS = re.compile(r"[^a-z\s]")      # punctuation and digits

STOP_WORDS = ENGLISH_STOP_WORDS              # scikit-learn's built-in English list
STEMMER = PorterStemmer()                    # pure Python, needs no download


# ------------------------------------------------------------------ cleaning
def clean_text(text):
    """Light cleaning, in this order: lowercase; remove order references,
    web addresses, user mentions and hashtags; remove punctuation and digits;
    split into word tokens. Returns a list of tokens."""
    text = str(text).lower()
    for pattern in (ORDER_REFERENCE, WEB_ADDRESS, MENTION, HASHTAG):
        text = pattern.sub(" ", text)
    text = NON_LETTERS.sub(" ", text)
    return text.split()


def preprocess(text):
    """clean_text, then remove English stop words and apply Porter stemming.
    Returns a list of stemmed tokens."""
    return [STEMMER.stem(token) for token in clean_text(text) if token not in STOP_WORDS]


def wordnet_lemmatizer():
    """NLTK's WordNet lemmatizer, downloading the WordNet data automatically
    the first time (free, no account). Used only for the report's
    stemming-versus-lemmatization comparison."""
    import nltk
    from nltk.stem import WordNetLemmatizer
    try:
        nltk.corpus.wordnet.ensure_loaded()
    except LookupError:
        nltk.download("wordnet", quiet=True)
    return WordNetLemmatizer()


def stem_versus_lemma(texts, count=3, table_size=10):
    """Corpus words (after clean_text, stop words removed) where Porter
    stemming and WordNet lemmatization disagree.

    Returns (chosen, table): the `count` words picked for the report, first
    preferring words whose stem merges two or more surface forms seen in the
    corpus (the behaviour that matters for routing), then by frequency; and
    the `table_size` most frequent disagreeing words."""
    lemmatizer = wordnet_lemmatizer()
    frequency = Counter(token for text in texts for token in clean_text(text)
                        if token not in STOP_WORDS)
    forms_by_stem = {}
    for word in frequency:
        forms_by_stem.setdefault(STEMMER.stem(word), set()).add(word)
    rows = []
    for word, occurrences in frequency.most_common():
        stem, lemma = STEMMER.stem(word), lemmatizer.lemmatize(word)
        if stem != lemma:
            forms = sorted(forms_by_stem[stem])
            rows.append({"word": word, "occurrences": occurrences, "porter_stem": stem,
                         "wordnet_lemma": lemma, "corpus_forms_sharing_stem": forms})
    chosen = sorted(rows, key=lambda r: (len(r["corpus_forms_sharing_stem"]) < 2,
                                         -r["occurrences"]))[:count]
    return chosen, rows[:table_size]


def read_ticket_texts(path=TICKETS_RAW):
    """The tickets file as a DataFrame (ticket_id, order_id, ticket_text, category)."""
    return pd.read_csv(path)


def main():
    tickets = read_ticket_texts()
    tickets["clean"] = tickets["ticket_text"].map(clean_text)
    tickets["preprocessed"] = tickets["ticket_text"].map(preprocess)

    chosen_words, disagreement_table = stem_versus_lemma(tickets["ticket_text"])
    results = {
        "tickets": len(tickets),
        "examples": tickets.head(5)[["ticket_id", "ticket_text", "clean", "preprocessed"]]
                    .to_dict(orient="records"),
        "stem_versus_lemma": {"chosen": chosen_words, "table": disagreement_table},
    }
    print(tickets.head(5)[["ticket_text", "preprocessed"]].to_string())
    print("chosen words:", [(r["word"], r["porter_stem"], r["wordnet_lemma"]) for r in chosen_words])
    TEXT_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
