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
from src.text import WEB_ADDRESS

WEB_ADDRESS_PLACEHOLDER = "⟨web address⟩"


def load_json(path):
    """Return the parsed JSON file, or an empty dict when it does not exist yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def without_links(text):
    """Raw ticket text with web addresses replaced by a placeholder, so the
    report contains no links (clean_text removes them anyway)."""
    return WEB_ADDRESS.sub(WEB_ADDRESS_PLACEHOLDER, text)


def code_list(items):
    return ", ".join(f"`{item}`" for item in items)


# ------------------------------------------------------------------ cleaning
def cleaning_section(text):
    examples = pd.DataFrame(text["examples"]).set_index("ticket_id")
    examples = pd.DataFrame({
        "original ticket": examples["ticket_text"].map(without_links),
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
        "Five tickets before and after cleaning (tokens joined by spaces). Web addresses in the "
        f"original text are shown as {WEB_ADDRESS_PLACEHOLDER} so this report holds no links; "
        "`clean_text` removes them:",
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


# ------------------------------------------------------------- vectorisers
def vectoriser_section(text):
    vec = text["vectorisers"]
    example = vec["worked_example"]
    matrices = pd.DataFrame({
        "Bag of Words (CountVectorizer)": {"rows (tickets)": vec["bag_of_words"]["shape"][0],
                                          "columns (vocabulary)": vec["bag_of_words"]["shape"][1],
                                          "zero cells %": vec["bag_of_words"]["zero_cells_percent"]},
        "TF-IDF (TfidfVectorizer)": {"rows (tickets)": vec["tfidf"]["shape"][0],
                                     "columns (vocabulary)": vec["tfidf"]["shape"][1],
                                     "zero cells %": vec["tfidf"]["zero_cells_percent"]},
    }).T
    top = pd.DataFrame(example["top_terms"], columns=["term", "tfidf_manual"]).set_index("term")
    term = example["term"]
    return [
        "## 2. Bag of Words and TF-IDF",
        "",
        "Both matrices are built over the 900 preprocessed tickets (the `preprocess` tokens).",
        "",
        f"Vocabulary size: **{vec['vocabulary_size']}** distinct terms.",
        "",
        markdown_table(matrices, index_label="matrix", decimals=2),
        "",
        "Each ticket uses only a handful of the vocabulary's terms, so almost every cell is "
        "zero; both matrices have the same zero cells because TF-IDF only re-weights the "
        "non-zero counts.",
        "",
        "### tfidf_manual, step by step",
        "",
        "`tfidf_manual(corpus, doc_index, term)` in `src/text.py`: term frequency = (count of "
        "the term in the document) / (total terms in the document); inverse document frequency "
        "= ln(total documents / documents containing the term) with the natural log; result = "
        "tf x idf.",
        "",
        f"Ticket **{example['ticket_id']}** (corpus index {example['doc_index']}): "
        f"\"{without_links(example['ticket_text'])}\"",
        "",
        f"Preprocessed tokens ({example['total_terms']}): `{' '.join(example['tokens'])}`",
        "",
        f"1. count of `{term}` in the ticket = {example['count']}",
        f"2. total terms in the ticket = {example['total_terms']}",
        f"3. tf = {example['count']} / {example['total_terms']} = {example['tf']:.6f}",
        f"4. total documents = {example['documents']}; documents containing `{term}` = "
        f"{example['documents_containing']}",
        f"5. idf = ln({example['documents']} / {example['documents_containing']}) = "
        f"ln({example['ratio']:.6f}) = {example['idf']:.6f}",
        f"6. tf-idf = {example['tf']:.6f} x {example['idf']:.6f} = **{example['tfidf']:.6f}**",
        "",
        f"The five highest-scoring terms of {example['ticket_id']} under `tfidf_manual`:",
        "",
        markdown_table(top, index_label="term", decimals=6),
        "",
        (f"`{term}` scores lowest of the five because it is the most common of them across the "
         "corpus (lowest idf); every term appears once in this ticket, so tf is the same for all. "
         if top.index[-1] == term and all(example["tokens"].count(t) == 1 for t in top.index)
         else "")
        + "scikit-learn's `TfidfVectorizer` gives different values because it smooths the idf "
        "(ln((1 + N) / (1 + df)) + 1) and scales each row to unit length; the formula above is "
        "the brief's.",
        "",
    ]


# ------------------------------------------------------------ class balance
def class_balance_section(text):
    counts = pd.Series(text["class_counts"], name="tickets")
    balanced = counts.nunique() == 1
    return [
        "## 3. Class balance",
        "",
        markdown_table(counts.to_frame().assign(**{"share %": 100 * counts / counts.sum()}),
                       index_label="category", decimals=2),
        "",
        f"Total: {counts.sum():,} tickets in {len(counts)} categories. "
        + ("The classes are exactly balanced, so accuracy and macro-F1 are not distorted by a "
           "majority class and no re-weighting is needed." if balanced else
           "The classes are not balanced, so macro-F1 is the headline metric."),
        "",
    ]


# -------------------------------------------------------------- classifiers
def per_class_table(summary):
    table = pd.DataFrame(summary["per_class"]).T[["precision", "recall", "f1", "support"]]
    table.columns = ["precision", "recall", "F1", "test tickets"]
    return table


def confusion_table(summary, categories):
    table = pd.DataFrame(summary["confusion_matrix"], index=[f"true: {c}" for c in categories],
                         columns=categories)
    table["row total"] = table.sum(axis=1)
    return table


def classifier_results_lines(summary, categories):
    return [
        markdown_table(per_class_table(summary), index_label="category", decimals=4),
        "",
        f"**Macro-F1: {summary['macro_f1']:.4f}** (accuracy {summary['accuracy']:.4f}).",
        "",
        "Confusion matrix (rows are the true category, columns the predicted one; each row "
        "sums to that category's test count):",
        "",
        markdown_table(confusion_table(summary, categories), index_label="true \\ predicted"),
        "",
    ]


def tfidf_classifier_section(text):
    split = pd.DataFrame(text["split"])
    split.loc["total"] = split.sum()
    classifier = text["tfidf_classifier"]
    return [
        "## 4. Classifier 1: TF-IDF + logistic regression",
        "",
        "Tickets split 80/20 with `random_state=42`, stratified on `category`:",
        "",
        markdown_table(split, index_label="category"),
        "",
        "`Pipeline(TfidfVectorizer(analyzer=preprocess), LogisticRegression)`: the vectoriser "
        f"is fitted on the training tickets only ({classifier['vocabulary_size_train']} terms). "
        "Saved to `models/ticket_tfidf_v1.pkl`; it takes raw ticket text.",
        "",
        *classifier_results_lines(classifier["test"], text["categories"]),
    ]


# ----------------------------------------------------------- neural network
def mlp_section(text):
    mlp = text["mlp_classifier"]
    settings = mlp["settings"]
    losses = pd.DataFrame(mlp["loss_log"]).set_index("epoch")
    losses.columns = ["training loss"]
    first, last = mlp["loss_log"][0], mlp["loss_log"][-1]
    train_f1, test_f1 = mlp["train"]["macro_f1"], mlp["test"]["macro_f1"]
    gap = train_f1 - test_f1
    loss_values = [row["training_loss"] for row in mlp["loss_log"]]
    upticks = sum(later > earlier for earlier, later in zip(loss_values, loss_values[1:]))
    train_count = mlp["embedding_shape"]["train"][0]
    return [
        "## 5. Classifier 2: sentence embeddings + PyTorch network",
        "",
        "The lightly cleaned tickets (`clean_text` tokens joined back together, no stop-word "
        "removal or stemming, so the sentence model sees natural word order) are encoded with "
        "`all-MiniLM-L6-v2` on the CPU (`src/embeddings.py`, downloaded automatically from the "
        "public Hugging Face hub on first use). The code asserts that the embedding matrices "
        f"have 384 columns: train {mlp['embedding_shape']['train']}, test "
        f"{mlp['embedding_shape']['test']}. Same split as classifier 1.",
        "",
        "Training setup (`TicketMLP` and `train_mlp` in `src/text.py`):",
        "",
        f"- `nn.Linear(384, {settings['hidden_dim']})` -> `nn.ReLU()` -> "
        f"`nn.Dropout({settings['dropout']})` -> `nn.Linear({settings['hidden_dim']}, 6)`, "
        "returning raw logits.",
        "- `nn.CrossEntropyLoss` applied to the raw logits and integer class indices.",
        f"- Optimiser: {settings['optimiser']} with learning rate {settings['learning_rate']}.",
        f"- {settings['epochs']} epochs, full batch (all {train_count} training tickets each step), with "
        "the five steps in order: `optimiser.zero_grad()`, forward pass, loss, "
        "`loss.backward()`, `optimiser.step()`.",
        f"- **Regularization: dropout ({settings['dropout']})** after the hidden layer. With "
        f"only {train_count} training tickets and 384 inputs, a {settings['hidden_dim']}-unit layer can memorise the training "
        f"set; randomly switching off {settings['dropout']:.0%} of hidden units each step stops "
        "the network relying on "
        "a few units and pushes it towards features that generalise.",
        "- Seeds fixed with `random.seed`, `numpy.random.seed` and `torch.manual_seed` (42), "
        "`torch.use_deterministic_algorithms(True)`, CPU only: reruns give identical weights.",
        "",
        f"Training loss, recorded every {settings['loss_every']} epochs (and at epoch 1):",
        "",
        markdown_table(losses, index_label="epoch", decimals=4),
        "",
        "Evaluation on the test set uses `network.eval()` (dropout off) inside "
        "`torch.no_grad()`, so no gradients are computed and no parameters change. Saved to "
        "`models/ticket_mlp_v1.pt`.",
        "",
        *classifier_results_lines(mlp["test"], text["categories"]),
        f"**Overfitting.** The training loss falls from {first['training_loss']:.4f} to "
        f"{last['training_loss']:.4f}"
        + (f", rising slightly in only {upticks} of the {len(loss_values) - 1} intervals between "
           "recorded points (dropout makes each "
           "step's loss a little noisy), so training converged steadily"
           if upticks else " at every recorded point, so training converged steadily")
        + f"; training macro-F1 ({train_f1:.4f}) is only {gap:.4f} above test macro-F1 "
        f"({test_f1:.4f}). "
        + ("A gap that small means the network has not memorised the training tickets: what it "
           "learned carries over to unseen tickets almost unchanged."
           if gap < 0.05 else
           "That gap shows some overfitting: the network fits training tickets better than "
           "new ones."),
        "",
    ]


# --------------------------------------------------------- compare and route
CLASSIFIER_NAMES = {"tfidf": "TF-IDF + logistic regression",
                    "embedding_mlp": "MiniLM embeddings + PyTorch network"}


def comparison_section(text):
    routing = text["routing"]
    chosen, other = routing["chosen"], routing["other"]
    summaries = {"tfidf": text["tfidf_classifier"]["test"], "embedding_mlp": text["mlp_classifier"]["test"]}
    comparison = pd.DataFrame({
        CLASSIFIER_NAMES[name]: {**{f"F1 {c}": summaries[name]["per_class"][c]["f1"]
                                    for c in text["categories"]},
                                 "macro-F1": summaries[name]["macro_f1"],
                                 "wrong test tickets": routing["error_counts"][name]}
        for name in ["tfidf", "embedding_mlp"]})
    errors = pd.DataFrame(routing["errors"])
    errors_table = pd.DataFrame({
        "ticket text": errors["ticket_text"].map(without_links),
        "true": errors["true"],
        "TF-IDF predicted": errors["tfidf_prediction"],
        "network predicted": errors["embedding_mlp_prediction"],
        "wrong by": errors["wrong_by"].map(lambda names: ", ".join(
            "network" if n == "embedding_mlp" else "TF-IDF" for n in names)),
        "likely cause": errors["cause"],
    })
    errors_table.index = errors["ticket_id"]
    is_distractor = errors["cause"].str.startswith("second, distracting complaint")
    distractor_errors = int(is_distractor.sum())
    distractor_by = {name: int((is_distractor & errors["wrong_by"].map(lambda w: name in w)).sum())
                     for name in ["tfidf", "embedding_mlp"]}
    example = routing["classify_ticket_example"]
    chosen_errors, other_errors = routing["error_counts"][chosen], routing["error_counts"][other]
    return [
        "## 6. Comparison, error analysis and routing choice",
        "",
        markdown_table(comparison, index_label="test set (180 tickets)", decimals=4),
        "",
        "### Wrong predictions",
        "",
        f"Every distinct test ticket that either classifier got wrong ({len(errors_table)} "
        f"tickets), the better classifier's ({CLASSIFIER_NAMES[chosen]}, {chosen_errors} "
        f"errors) first, then the other's ({CLASSIFIER_NAMES[other]}, {other_errors} errors). "
        "Causes are found by rule in `likely_cause` (`src/text.py`): a ticket with an \"also\" "
        "clause has its clause classified on its own, and the words named are the clause words "
        "with the largest TF-IDF logistic-regression weights for the wrongly predicted category.",
        "",
        markdown_table(errors_table, index_label="ticket"),
        "",
        f"{distractor_errors} of the {len(errors_table)} errors are tickets whose second, "
        "distracting complaint was classified instead of the main one. The generator adds such "
        "a clause to about a quarter of tickets and the label is always the first complaint, "
        "but neither classifier is told which complaint comes first and matters, so when the "
        "second complaint has the more distinctive words it can win.",
        "",
        f"### Routing classifier: {CLASSIFIER_NAMES[chosen]}",
        "",
        f"**Chosen for routing in Parts E and F: {CLASSIFIER_NAMES[chosen]}**, because it has the "
        f"higher test macro-F1 ({routing['macro_f1'][chosen]:.4f} against "
        f"{routing['macro_f1'][other]:.4f}) and makes fewer errors ({chosen_errors} against "
        f"{other_errors})"
        + (f", including fewer on tickets with a distracting second complaint "
           f"({distractor_by[chosen]} against {distractor_by[other]}). A plausible reason is that "
           "the sentence embedding represents the ticket as a whole, word order included, "
           "rather than adding up word weights, so the opening complaint is less easily "
           "outvoted."
           if chosen == "embedding_mlp" and distractor_by[chosen] < distractor_by[other] else ".")
        + (" The cost is a 384-dimension embedding model at prediction time (slower and larger "
           "than the TF-IDF pipeline), which is acceptable for routing one ticket at a time."
           if chosen == "embedding_mlp" else ""),
        "",
        "**Limitation:** this choice was made on the test set, as the brief specifies, so the "
        "chosen classifier's test macro-F1 is a slightly optimistic estimate for new tickets.",
        "",
        "`classify_ticket(text)` in `src/text.py` returns `(category, confidence)` from the "
        f"chosen classifier (`ROUTING_CLASSIFIER = \"{chosen}\"`). Check: "
        f"`classify_ticket(\"{example['text']}\")` returns `(\"{example['category']}\", "
        f"{example['confidence']:.4f})`.",
        "",
    ]


# ---------------------------------------------------------------------- main
def text_report(text):
    lines = ["# Text report (Part C)", "",
             "Written by `python -m src.part_c_reports` from the output of "
             "`python -m src.text`.", ""]
    if "examples" in text:
        lines += cleaning_section(text)
    if "vectorisers" in text:
        lines += vectoriser_section(text)
    if "class_counts" in text:
        lines += class_balance_section(text)
    if "tfidf_classifier" in text:
        lines += tfidf_classifier_section(text)
    if "mlp_classifier" in text:
        lines += mlp_section(text)
    if "routing" in text:
        lines += comparison_section(text)
    return "\n".join(lines).rstrip() + "\n"


def main():
    text = load_json(TEXT_RESULTS)
    TEXT_REPORT.write_text(text_report(text), encoding="utf-8")
    print(f"wrote {TEXT_REPORT.name}")


if __name__ == "__main__":
    main()
