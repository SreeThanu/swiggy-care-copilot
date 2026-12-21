"""Part C: ticket text cleaning, vectorising and classification.

Run from the repository root:
    python -m src.text
It reads data/raw/tickets.csv and writes models/text_results.json, which
python -m src.part_c_reports turns into docs/text_report.md.
"""
import json
import math
import re
from collections import Counter

import joblib
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import RANDOM_STATE, TEXT_RESULTS, TICKET_TFIDF_MODEL, TICKETS_RAW

TEST_SIZE = 0.20

# Regular expressions for clean_text. Order references go first, before the
# hashtag and digit rules could break "order #ORD000123" into pieces.
ORDER_REFERENCE = re.compile(r"\border\s*#\s*ord\d+|#?\bord\d{6}\b")
WEB_ADDRESS = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#\w+")
NON_LETTERS = re.compile(r"[^a-z\s]")      # punctuation and digits

STOP_WORDS = ENGLISH_STOP_WORDS              # scikit-learn's built-in English list
STEMMER = PorterStemmer()                    # pure Python, needs no download

WORKED_EXAMPLE_TERM = "refund"               # already a Porter stem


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


# ------------------------------------------------------ bag of words, TF-IDF
def as_tokens(document):
    """A document as a token list: lists pass through, strings split on spaces."""
    return list(document) if isinstance(document, (list, tuple)) else str(document).split()


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of one term in one document, computed by hand.

    corpus is a list of documents, each a list of tokens (or a string of
    space-separated tokens).
      tf  = (count of term in the document) / (total terms in the document)
      idf = ln(total documents / documents containing the term)
    Returns tf * idf (0.0 when the term is in no document)."""
    documents = [as_tokens(document) for document in corpus]
    tokens = documents[doc_index]
    tf = tokens.count(term) / len(tokens) if tokens else 0.0
    containing = sum(term in document for document in documents)
    if containing == 0:
        return 0.0
    return tf * math.log(len(documents) / containing)


def tfidf_worked_example(corpus, doc_index, term):
    """Every intermediate number of tfidf_manual, for the report."""
    documents = [as_tokens(document) for document in corpus]
    tokens = documents[doc_index]
    containing = sum(term in document for document in documents)
    return {
        "doc_index": doc_index, "term": term, "tokens": tokens,
        "count": tokens.count(term), "total_terms": len(tokens),
        "tf": tokens.count(term) / len(tokens),
        "documents": len(documents), "documents_containing": containing,
        "ratio": len(documents) / containing,
        "idf": math.log(len(documents) / containing),
        "tfidf": tfidf_manual(corpus, doc_index, term),
    }


def top_terms_manual(corpus, doc_index, k=5):
    """The k highest-scoring distinct terms of one document under tfidf_manual
    (ties broken alphabetically)."""
    terms = sorted(set(as_tokens(corpus[doc_index])))
    scored = [(term, tfidf_manual(corpus, doc_index, term)) for term in terms]
    return sorted(scored, key=lambda pair: (-pair[1], pair[0]))[:k]


def matrix_summary(matrix):
    """Shape and percentage of zero cells of a sparse document-term matrix."""
    rows, columns = matrix.shape
    return {"shape": [int(rows), int(columns)],
            "zero_cells_percent": float(100 * (1 - matrix.nnz / (rows * columns)))}


# -------------------------------------------------------------- classifiers
def split_tickets(tickets):
    """80/20 train/test split of the tickets, stratified on category, random_state=42."""
    return train_test_split(tickets, test_size=TEST_SIZE, stratify=tickets["category"],
                            random_state=RANDOM_STATE)


def tfidf_logistic_pipeline():
    """TF-IDF over preprocess tokens, then logistic regression. Takes raw
    ticket text; the vectoriser is fitted only on the texts the pipeline is
    fitted on (the training tickets)."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(analyzer=preprocess)),
        ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])


def classification_summary(true_labels, predicted_labels, categories):
    """Per-class precision, recall, F1 and support, macro-F1, accuracy and the
    confusion matrix (rows true, columns predicted, in `categories` order)."""
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predicted_labels, labels=categories, average=None, zero_division=0)
    return {
        "per_class": {category: {"precision": float(p), "recall": float(r), "f1": float(f),
                                 "support": int(s)}
                      for category, p, r, f, s in zip(categories, precision, recall, f1, support)},
        "macro_f1": float(f1_score(true_labels, predicted_labels, labels=categories,
                                   average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "confusion_matrix": confusion_matrix(true_labels, predicted_labels,
                                             labels=categories).tolist(),
    }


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

    # Task 2: Bag of Words and TF-IDF over the preprocessed tickets
    corpus = tickets["preprocessed"].tolist()
    bag_of_words = CountVectorizer(analyzer=as_tokens)
    tfidf = TfidfVectorizer(analyzer=as_tokens)
    bow_matrix = bag_of_words.fit_transform(corpus)
    tfidf_matrix = tfidf.fit_transform(corpus)
    # Worked example: the first ticket containing "refund", or the first
    # ticket's first term if none did.
    example_index = next((i for i, tokens in enumerate(corpus) if WORKED_EXAMPLE_TERM in tokens), 0)
    example_term = WORKED_EXAMPLE_TERM if WORKED_EXAMPLE_TERM in corpus[example_index] else corpus[0][0]
    results["vectorisers"] = {
        "vocabulary_size": len(bag_of_words.vocabulary_),
        "tfidf_vocabulary_size": len(tfidf.vocabulary_),
        "bag_of_words": matrix_summary(bow_matrix),
        "tfidf": matrix_summary(tfidf_matrix),
        "worked_example": {
            "ticket_id": tickets.loc[example_index, "ticket_id"],
            "ticket_text": tickets.loc[example_index, "ticket_text"],
            **tfidf_worked_example(corpus, example_index, example_term),
            "top_terms": top_terms_manual(corpus, example_index),
        },
    }
    vectorisers = results["vectorisers"]
    print("vocabulary", vectorisers["vocabulary_size"], "BoW", vectorisers["bag_of_words"],
          "TF-IDF", vectorisers["tfidf"])
    print("worked example", {k: v for k, v in vectorisers["worked_example"].items() if k != "tokens"})

    # Task 3: class balance
    results["class_counts"] = {category: int(count) for category, count in
                               tickets["category"].value_counts().sort_index().items()}
    print("class counts", results["class_counts"])

    # Task 4: classifier 1, TF-IDF + logistic regression
    categories = sorted(tickets["category"].unique())
    train_tickets, test_tickets = split_tickets(tickets)
    tfidf_classifier = tfidf_logistic_pipeline().fit(train_tickets["ticket_text"],
                                                     train_tickets["category"])
    tfidf_predictions = tfidf_classifier.predict(test_tickets["ticket_text"])
    joblib.dump(tfidf_classifier, TICKET_TFIDF_MODEL)
    results["categories"] = categories
    results["split"] = {
        "train": {c: int(n) for c, n in train_tickets["category"].value_counts().sort_index().items()},
        "test": {c: int(n) for c, n in test_tickets["category"].value_counts().sort_index().items()},
    }
    results["tfidf_classifier"] = {
        "vocabulary_size_train": len(tfidf_classifier.named_steps["tfidf"].vocabulary_),
        "test": classification_summary(test_tickets["category"], tfidf_predictions, categories),
    }
    print("TF-IDF + LR macro-F1", round(results["tfidf_classifier"]["test"]["macro_f1"], 4))
    TEXT_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
