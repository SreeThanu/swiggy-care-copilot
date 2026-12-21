"""Part C acceptance checks: every criterion in the brief as an assertion.

Run from the repository root (after the Part C commands in README):
    python -m src.check_part_c
Prints PASS or FAIL for each check and exits with status 1 if any fail.
"""
import inspect
import math
import re
from collections import Counter

import numpy as np
import torch
from torch import nn

from src import part_c_reports, text
from src.check_part_b import check_requirements_pinned
from src.config import PROJECT_ROOT, TEXT_REPORT, TEXT_RESULTS
from src.embeddings import embed_texts
from src.text import (
    ROUTING_CLASSIFIER, TicketMLP, classify_ticket, clean_text, load_mlp_classifier,
    load_tfidf_classifier, mlp_predict, preprocess, read_ticket_texts, split_tickets,
    tfidf_manual,
)

# Words that only exist inside the removed web addresses, mentions and hashtags.
REMOVED_SPAN_WORDS = {"http", "https", "www", "example", "com", "worstservice", "support"}


def load_state():
    tickets = read_ticket_texts()
    train_tickets, test_tickets = split_tickets(tickets)
    return {"tickets": tickets, "train": train_tickets, "test": test_tickets,
            "results": part_c_reports.load_json(TEXT_RESULTS),
            "report": TEXT_REPORT.read_text(encoding="utf-8")}


# --------------------------------------------------------------- the checks
def check_clean_text_all_tickets(s):
    for ticket in s["tickets"]["ticket_text"]:
        tokens = clean_text(ticket)
        bad = [t for t in tokens if not re.fullmatch(r"[a-z]+", t) or t in REMOVED_SPAN_WORDS]
        assert not bad, f"{ticket!r} -> leftover {bad}"
    assert clean_text("Late!! order #ORD000123 see https://x.example.com/t/1 @support #bad 42") == \
        ["late", "see"], "a removal rule is missing"


def check_cleaning_report(s):
    assert len(s["results"]["examples"]) == 5
    chosen = s["results"]["stem_versus_lemma"]["chosen"]
    assert len(chosen) == 3 and all(r["porter_stem"] != r["wordnet_lemma"] for r in chosen)
    assert "**Chosen: stemming.**" in s["report"]


def check_vectorisers(s):
    vec = s["results"]["vectorisers"]
    assert vec["bag_of_words"]["shape"] == [900, vec["vocabulary_size"]]
    assert vec["tfidf"]["shape"] == [900, vec["vocabulary_size"]]
    assert 0 < vec["bag_of_words"]["zero_cells_percent"] < 100


def check_tfidf_manual_formula(s):
    corpus = s["tickets"]["ticket_text"].map(preprocess).tolist()
    document_frequency = Counter(term for tokens in corpus for term in set(tokens))
    for doc_index in [0, 7, 123, 456, 899]:
        tokens = corpus[doc_index]
        for term in set(tokens):
            expected = (tokens.count(term) / len(tokens)) * math.log(len(corpus) / document_frequency[term])
            assert abs(tfidf_manual(corpus, doc_index, term) - expected) < 1e-12, (doc_index, term)


def check_tfidf_report_arithmetic(s):
    example = s["results"]["vectorisers"]["worked_example"]
    corpus = s["tickets"]["ticket_text"].map(preprocess).tolist()
    value = tfidf_manual(corpus, example["doc_index"], example["term"])
    assert f"**{value:.6f}**" in s["report"], "report result differs from tfidf_manual"
    assert abs(example["tf"] * example["idf"] - value) < 1e-4
    assert f"= {example['tf']:.6f}" in s["report"] and f"= {example['idf']:.6f}" in s["report"]
    assert len(example["top_terms"]) == 5


def check_class_counts(s):
    counts = s["results"]["class_counts"]
    assert counts == s["tickets"]["category"].value_counts().to_dict() and sum(counts.values()) == 900


def check_classifier_1(s):
    pipeline = load_tfidf_classifier()
    predictions = pipeline.predict(s["test"]["ticket_text"])
    from sklearn.metrics import f1_score
    macro = f1_score(s["test"]["category"], predictions, average="macro")
    assert macro >= 0.85, f"macro-F1 {macro:.4f} below 0.85"
    summary = s["results"]["tfidf_classifier"]["test"]
    assert abs(macro - summary["macro_f1"]) < 1e-12
    assert [sum(row) for row in summary["confusion_matrix"]] == [30] * 6
    assert len(summary["confusion_matrix"]) == 6 and all(len(r) == 6 for r in summary["confusion_matrix"])


def check_classifier_2_setup(s):
    network = TicketMLP()
    layers = list(network.modules())
    assert sum(isinstance(m, nn.Linear) for m in layers) >= 2
    assert any(isinstance(m, nn.ReLU) for m in layers)
    assert any(isinstance(m, (nn.Dropout, nn.BatchNorm1d)) for m in layers)
    source = inspect.getsource(text.train_mlp)
    assert "nn.CrossEntropyLoss()" in source and "torch.long" in source
    steps = ["optimiser.zero_grad()", "network(inputs)", "loss_function(logits", "loss.backward()",
             "optimiser.step()"]
    positions = [source.find(step) for step in steps]
    assert all(p >= 0 for p in positions) and positions == sorted(positions), "five steps out of order"
    settings = s["results"]["mlp_classifier"]["settings"]
    assert settings["epochs"] >= 100 and settings["learning_rate"] > 0
    assert len(s["results"]["mlp_classifier"]["loss_log"]) >= 10


def check_embeddings_384(s):
    shapes = s["results"]["mlp_classifier"]["embedding_shape"]
    assert shapes["train"][1] == 384 and shapes["test"][1] == 384
    assert "assert train_vectors.shape[1] == EMBEDDING_DIM" in inspect.getsource(text.main)


def check_classifier_2_evaluation(s):
    source = inspect.getsource(mlp_predict)
    assert "network.eval()" in source and "torch.no_grad()" in source
    network, categories = load_mlp_classifier()
    before = [p.clone() for p in network.parameters()]
    index, _ = mlp_predict(network, embed_texts(s["test"]["ticket_text"].map(text.light_clean)))
    assert all(torch.equal(a, b) for a, b in zip(before, network.parameters())), "weights changed"
    from sklearn.metrics import f1_score
    macro = f1_score(s["test"]["category"], [categories[i] for i in index], average="macro")
    assert abs(macro - s["results"]["mlp_classifier"]["test"]["macro_f1"]) < 1e-9
    assert "**Overfitting.**" in s["report"]


def check_error_analysis(s):
    errors = s["results"]["routing"]["errors"]
    assert len({e["ticket_id"] for e in errors}) >= 5
    test_labels = dict(zip(s["test"]["ticket_id"], s["test"]["category"]))
    for error in errors:
        assert error["ticket_id"] in test_labels and error["cause"]
        predicted = [error[f"{name}_prediction"] for name in error["wrong_by"]]
        assert all(p != error["true"] for p in predicted)
    chosen = s["results"]["routing"]["chosen"]
    first_other = next((i for i, e in enumerate(errors) if chosen not in e["wrong_by"]), len(errors))
    assert all(chosen in e["wrong_by"] for e in errors[:first_other]), "better classifier's errors not first"


def check_routing_choice(s):
    routing = s["results"]["routing"]
    macro = routing["macro_f1"]
    assert ROUTING_CLASSIFIER == routing["chosen"] == max(macro, key=lambda name: (macro[name], name == "tfidf"))
    assert "**Limitation:** this choice was made on the test set" in s["report"]


def check_classify_ticket(s):
    category, confidence = classify_ticket("my order has not arrived and it is late")
    assert category == "late_delivery", category
    assert 0 < confidence <= 1


def check_report_written_by_code(s):
    assert s["report"] == part_c_reports.text_report(s["results"]), \
        "text_report.md differs from what the code writes"


def check_readme_commands(s):
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    commands = ["python -m src.part_b_reports", "python -m src.text", "python -m src.part_c_reports"]
    positions = [readme.find(command) for command in commands]
    assert all(p >= 0 for p in positions) and positions == sorted(positions), "README order wrong"


def check_seeded_cpu(s):
    source = inspect.getsource(text.set_seeds)
    assert "torch.manual_seed" in source and "np.random.seed" in source
    assert next(load_mlp_classifier()[0].parameters()).device.type == "cpu"


CHECKS = [
    ("clean_text leaves no web address, mention, hashtag, order ref, punctuation or digit (900 tickets)",
     check_clean_text_all_tickets),
    ("five cleaned examples and three stem/lemma words in report", check_cleaning_report),
    ("Bag of Words and TF-IDF shapes, vocabulary, zero cells", check_vectorisers),
    ("tfidf_manual follows the stated formulas (natural log)", check_tfidf_manual_formula),
    ("report arithmetic matches tfidf_manual to 4+ decimals; 5 top terms", check_tfidf_report_arithmetic),
    ("class counts per category", check_class_counts),
    ("classifier 1 macro-F1 >= 0.85; 6x6 confusion rows sum to 30", check_classifier_1),
    ("classifier 2: 2 Linear + ReLU, CrossEntropyLoss, regularization, 5 steps in order, >=100 epochs, >=10 loss points",
     check_classifier_2_setup),
    ("embedding matrix asserted to have 384 columns", check_embeddings_384),
    ("classifier 2 evaluated in eval mode with no gradient updates; report explains overfitting",
     check_classifier_2_evaluation),
    (">= 5 distinct wrong predictions with causes, better classifier first", check_error_analysis),
    ("routing classifier = higher test macro-F1; limitation stated", check_routing_choice),
    ('classify_ticket("my order has not arrived and it is late") -> late_delivery', check_classify_ticket),
    ("text_report.md is exactly what the code writes", check_report_written_by_code),
    ("PyTorch seeded, CPU only", check_seeded_cpu),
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
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} Part C checks passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
