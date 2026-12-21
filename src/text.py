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

import random
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import torch
from nltk.stem import PorterStemmer
from torch import nn
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    EMBEDDING_DIM, RANDOM_STATE, TEXT_RESULTS, TICKET_MLP_MODEL, TICKET_TFIDF_MODEL, TICKETS_RAW,
)
from src.embeddings import embed_texts

TEST_SIZE = 0.20

# Neural network settings (classifier 2).
MLP_HIDDEN = 128
MLP_DROPOUT = 0.3
MLP_LEARNING_RATE = 0.001       # Adam
MLP_EPOCHS = 200
LOSS_EVERY = 10

# The routing classifier used by classify_ticket (Parts E and F): the one with
# the higher test macro-F1 in docs/text_report.md section 6, chosen on the
# test set as the brief allows. src/check_part_c.py asserts this matches.
ROUTING_CLASSIFIER = "embedding_mlp"
CLASSIFY_TICKET_EXAMPLE = "my order has not arrived and it is late"

# Regular expressions for clean_text. Order references go first, before the
# hashtag and digit rules could break "order #ORD000123" into pieces.
ORDER_REFERENCE = re.compile(r"\border\s*#\s*ord\d+|#?\bord\d{6}\b")
WEB_ADDRESS = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@\w+")
HASHTAG = re.compile(r"#\w+")
NON_LETTERS = re.compile(r"[^a-z\s]")      # punctuation and digits

# A second complaint is joined on with ", also ..." (error analysis only).
ALSO_CLAUSE = re.compile(r",\s*also\s+", flags=re.IGNORECASE)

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


# ------------------------------------------------- embeddings + neural network
class TicketMLP(nn.Module):
    """Two linear layers with a ReLU between them and dropout for
    regularization; outputs raw logits (CrossEntropyLoss applies softmax)."""

    def __init__(self, input_dim=EMBEDDING_DIM, hidden_dim=MLP_HIDDEN, classes=6,
                 dropout=MLP_DROPOUT):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, classes),
        )

    def forward(self, inputs):
        return self.layers(inputs)


def light_clean(text):
    """clean_text tokens joined back into a sentence (no stop-word removal or
    stemming), the input for the sentence-embedding model."""
    return " ".join(clean_text(text))


def set_seeds(seed=RANDOM_STATE):
    """Fix every random source used in training so results reproduce on CPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def train_mlp(train_vectors, train_labels, categories):
    """Train TicketMLP full-batch for MLP_EPOCHS epochs with the five-step loop.
    Returns the network and the training loss recorded every LOSS_EVERY epochs."""
    set_seeds()
    network = TicketMLP(classes=len(categories))
    loss_function = nn.CrossEntropyLoss()           # raw logits + integer class indices
    optimiser = torch.optim.Adam(network.parameters(), lr=MLP_LEARNING_RATE)
    inputs = torch.tensor(train_vectors, dtype=torch.float32)
    targets = torch.tensor(train_labels, dtype=torch.long)
    loss_log = []
    network.train()
    for epoch in range(1, MLP_EPOCHS + 1):
        optimiser.zero_grad()                       # 1. clear gradients
        logits = network(inputs)                    # 2. forward pass
        loss = loss_function(logits, targets)       # 3. loss
        loss.backward()                             # 4. backward pass
        optimiser.step()                            # 5. parameter update
        if epoch == 1 or epoch % LOSS_EVERY == 0:
            loss_log.append({"epoch": epoch, "training_loss": float(loss.item())})
    return network, loss_log


def mlp_predict(network, vectors):
    """Predicted class index and softmax confidence, in evaluation mode with
    no gradient tracking (dropout off, no parameter updates)."""
    network.eval()
    with torch.no_grad():
        probabilities = torch.softmax(network(torch.tensor(vectors, dtype=torch.float32)), dim=1)
    confidence, index = probabilities.max(dim=1)
    return index.numpy(), confidence.numpy()


# ----------------------------------------------------------- error analysis
def strongest_words(tfidf_classifier, text, category, k=3):
    """The preprocessed words of `text` that push the TF-IDF logistic
    regression most towards `category` (largest positive coefficients)."""
    vectoriser = tfidf_classifier.named_steps["tfidf"]
    model = tfidf_classifier.named_steps["model"]
    weights = model.coef_[list(model.classes_).index(category)]
    scored = {token: float(weights[vectoriser.vocabulary_[token]])
              for token in set(preprocess(text)) if token in vectoriser.vocabulary_}
    # Words from one template sentence always occur together and so get equal
    # weights; ties are broken alphabetically so every run names the same words.
    ranked = sorted(scored.items(), key=lambda pair: (-pair[1], pair[0]))
    return [token for token, weight in ranked[:k] if weight > 0]


def likely_cause(tfidf_classifier, text, true_category, predicted_category):
    """A short, rule-based explanation of one wrong prediction.

    A ticket with an ", also ..." clause carries a second complaint; that clause
    is classified on its own, and if its category is the wrong prediction the
    classifier followed the distracting complaint. The words that point to the
    predicted category come from the TF-IDF model's coefficients."""
    parts = ALSO_CLAUSE.split(text, maxsplit=1)
    if len(parts) == 2:
        also_clause = parts[1]
        clause_category = tfidf_classifier.predict([also_clause])[0]
        words = strongest_words(tfidf_classifier, also_clause, predicted_category)
        if clause_category == predicted_category:
            return (f"second, distracting complaint: the \"also\" clause on its own is "
                    f"classified {clause_category} (words {', '.join(words) or 'n/a'}) and "
                    f"outweighed the main {true_category} complaint")
        return (f"two complaints in one ticket blur the signal: the main {true_category} "
                f"complaint and an \"also\" {clause_category} clause; the prediction "
                f"{predicted_category} sits between them (ambiguity)")
    words = strongest_words(tfidf_classifier, text, predicted_category)
    return (f"vocabulary overlap: {', '.join(words)} are also strong {predicted_category} words"
            if words else "ambiguous wording with few category-specific words")


# ------------------------------------------------------------------- routing
@lru_cache(maxsize=1)
def load_tfidf_classifier():
    """The saved TF-IDF + logistic regression pipeline."""
    return joblib.load(TICKET_TFIDF_MODEL)


@lru_cache(maxsize=1)
def load_mlp_classifier():
    """The saved embedding network and its category order, in evaluation mode."""
    checkpoint = torch.load(TICKET_MLP_MODEL, map_location="cpu")
    network = TicketMLP(hidden_dim=checkpoint["hidden_dim"], classes=len(checkpoint["categories"]),
                        dropout=checkpoint["dropout"])
    network.load_state_dict(checkpoint["state_dict"])
    network.eval()
    return network, checkpoint["categories"]


def classify_ticket(text, classifier=None):
    """Route one ticket: returns (category, confidence) from the classifier
    chosen in docs/text_report.md section 6 (ROUTING_CLASSIFIER), or from the
    one named by `classifier` ("tfidf" or "embedding_mlp")."""
    classifier = classifier or ROUTING_CLASSIFIER
    if classifier == "tfidf":
        pipeline = load_tfidf_classifier()
        probabilities = pipeline.predict_proba([text])[0]
        best = int(np.argmax(probabilities))
        return str(pipeline.classes_[best]), float(probabilities[best])
    if classifier == "embedding_mlp":
        network, categories = load_mlp_classifier()
        index, confidence = mlp_predict(network, embed_texts([light_clean(text)]))
        return categories[int(index[0])], float(confidence[0])
    raise ValueError(f"unknown classifier {classifier!r}")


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

    # Task 5: classifier 2, MiniLM sentence embeddings + PyTorch network
    train_vectors = embed_texts(train_tickets["ticket_text"].map(light_clean))
    test_vectors = embed_texts(test_tickets["ticket_text"].map(light_clean))
    assert train_vectors.shape[1] == EMBEDDING_DIM and test_vectors.shape[1] == EMBEDDING_DIM, \
        "embedding matrix must have 384 columns"
    label_index = {category: index for index, category in enumerate(categories)}
    network, loss_log = train_mlp(train_vectors, train_tickets["category"].map(label_index).to_numpy(),
                                  categories)
    torch.save({"state_dict": network.state_dict(), "categories": categories,
                "hidden_dim": MLP_HIDDEN, "dropout": MLP_DROPOUT}, TICKET_MLP_MODEL)
    train_index, _ = mlp_predict(network, train_vectors)
    test_index, _ = mlp_predict(network, test_vectors)
    results["mlp_classifier"] = {
        "embedding_shape": {"train": list(train_vectors.shape), "test": list(test_vectors.shape)},
        "settings": {"hidden_dim": MLP_HIDDEN, "dropout": MLP_DROPOUT,
                     "learning_rate": MLP_LEARNING_RATE, "epochs": MLP_EPOCHS,
                     "optimiser": "Adam", "loss_every": LOSS_EVERY},
        "loss_log": loss_log,
        "train": classification_summary(train_tickets["category"],
                                        [categories[i] for i in train_index], categories),
        "test": classification_summary(test_tickets["category"],
                                       [categories[i] for i in test_index], categories),
    }
    mlp = results["mlp_classifier"]
    print("MLP losses", [(row["epoch"], round(row["training_loss"], 4)) for row in loss_log])
    print("MLP macro-F1 train", round(mlp["train"]["macro_f1"], 4), "test", round(mlp["test"]["macro_f1"], 4))

    # Task 6: compare, analyse errors, choose the routing classifier
    predictions = {"tfidf": list(tfidf_predictions), "embedding_mlp": [categories[i] for i in test_index]}
    macro = {"tfidf": results["tfidf_classifier"]["test"]["macro_f1"],
             "embedding_mlp": mlp["test"]["macro_f1"]}
    # Higher test macro-F1 wins; a tie goes to the simpler, faster TF-IDF model.
    better = "embedding_mlp" if macro["embedding_mlp"] > macro["tfidf"] else "tfidf"
    other = "tfidf" if better == "embedding_mlp" else "embedding_mlp"
    errors = []
    for position, (_, ticket) in enumerate(test_tickets.iterrows()):
        wrong_by = [name for name in (better, other) if predictions[name][position] != ticket["category"]]
        if wrong_by:
            first_wrong = wrong_by[0]
            errors.append({
                "ticket_id": ticket["ticket_id"], "ticket_text": ticket["ticket_text"],
                "true": ticket["category"],
                "tfidf_prediction": predictions["tfidf"][position],
                "embedding_mlp_prediction": predictions["embedding_mlp"][position],
                "wrong_by": wrong_by,
                "cause": likely_cause(tfidf_classifier, ticket["ticket_text"], ticket["category"],
                                      predictions[first_wrong][position]),
            })
    # The better classifier's errors first, then the other classifier's.
    errors.sort(key=lambda e: (better not in e["wrong_by"], e["ticket_id"]))
    example_category, example_confidence = classify_ticket(CLASSIFY_TICKET_EXAMPLE, better)
    results["routing"] = {
        "macro_f1": macro, "chosen": better, "other": other,
        "error_counts": {name: sum(p != t for p, t in zip(predictions[name], test_tickets["category"]))
                         for name in predictions},
        "errors": errors,
        "classify_ticket_example": {"text": CLASSIFY_TICKET_EXAMPLE, "category": example_category,
                                    "confidence": example_confidence},
    }
    print("routing", better, macro, "errors", results["routing"]["error_counts"])
    print("classify_ticket example", example_category, round(example_confidence, 4))
    TEXT_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
