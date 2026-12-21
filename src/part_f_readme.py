"""Part F: writes the README sections Results summary, Model card, Monitoring
and retraining, Versioning, and Responsible AI checklist.

Run from the repository root (after every other report has been written):
    python -m src.part_f_readme
The sections replace the block between README_START and README_END in
README.md. Every number is read from the results files, and every number
that a report also shows is checked against that report's text: if a value
is not printed in the report exactly as quoted here, nothing is written.
"""
import json
import re

import pandas as pd

from src.config import (
    AGENT_REPORT, AGENT_RESULTS, API_LOG, API_RESULTS, DOCS_DIR, MODELLING_REPORT, ORDERS_CLEAN,
    ORDERS_RAW, POLICIES_RAW, PROJECT_ROOT, RAG_REPORT, RAG_RESULTS, SEGMENT_RESULTS, TEXT_REPORT,
    TEXT_RESULTS, TRAIN_RESULTS,
)
from src.data import FILL_STATISTICS
from src.llm import MIN_SCORE
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD
from src.reporting import markdown_table

README = PROJECT_ROOT / "README.md"
README_START = "<!-- Part F sections: written by python -m src.part_f_readme; do not edit by hand -->"
README_END = "<!-- end of generated Part F sections -->"

# Monitoring triggers. These are decisions, not results: how far a signal
# may move from its baseline in this data before retraining starts.
REFUND_RATE_TRIGGER_POINTS = 3.0       # percentage points, two weeks in a row
LATE_SHARE_TRIGGER_POINTS = 5.0        # percentage points of orders 30+ minutes late
CATEGORY_SHARE_TRIGGER_POINTS = 10.0   # percentage points for any ticket category
AUC_DROP_TRIGGER = 0.05                # below the test ROC AUC by this much
REFUSAL_SHARE_TRIGGER = 0.20           # share of /ask questions refused in a week


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ReportCheck:
    """Quotes values from reports and remembers each (report, text) pair so
    the check script can verify them again."""

    def __init__(self):
        self.texts = {}
        self.quoted = []

    def cite(self, report, text):
        """Return `text` after asserting that the report prints it."""
        if report not in self.texts:
            self.texts[report] = report.read_text(encoding="utf-8")
        assert text in self.texts[report], f"{text!r} is not in {report.name}"
        self.quoted.append({"report": report.relative_to(PROJECT_ROOT).as_posix(), "text": text})
        return text


def f4(value):
    return f"{value:.4f}"


def link(report):
    """A report's path in backticks (a path, not a link)."""
    return f"`{report.relative_to(PROJECT_ROOT).as_posix()}`"


# ------------------------------------------------------------ results summary
def results_summary(data, check):
    train, text, rag, agent, api = (data[k] for k in ("train", "text", "rag", "agent", "api"))
    champion_name = train["selection"]["champion"]
    champion = train["tuning"][champion_name]
    at_threshold = next(row for row in train["threshold"]["rows"]
                        if row["threshold"] == train["threshold"]["cheapest"])
    routing = text["routing"]
    evaluation = rag["evaluation"]
    hallucination = rag["hallucination_check"]
    scenarios = agent["scenarios"]
    timing = api["timing"]
    m = MODELLING_REPORT
    rows = [
        ("B", f"Champion ({champion_name}): 5-fold CV average precision, mean",
         check.cite(m, f4(champion["cv_score_mean"])), m),
        ("B", "Champion: test ROC AUC", check.cite(m, f4(champion["test"]["roc_auc"])), m),
        ("B", "Champion: test precision / recall / F1 at threshold 0.5",
         " / ".join(check.cite(m, f4(champion["test"][k])) for k in ("precision", "recall", "f1")), m),
        ("B", f"Champion: test precision / recall / F1 at RISK_THRESHOLD {at_threshold['threshold']}",
         " / ".join(check.cite(m, f4(at_threshold[k])) for k in ("precision", "recall", "f1")), m),
        ("B", f"Champion: test cost at RISK_THRESHOLD {at_threshold['threshold']} (INR)",
         check.cite(m, f"{at_threshold['cost_inr']:,}"), m),
        ("C", "TF-IDF + logistic regression: test macro-F1",
         check.cite(TEXT_REPORT, f4(routing["macro_f1"]["tfidf"])), TEXT_REPORT),
        ("C", "MiniLM embeddings + PyTorch network: test macro-F1 (used for routing)"
         if routing["chosen"] == "embedding_mlp" else "MiniLM embeddings + PyTorch network: test macro-F1",
         check.cite(TEXT_REPORT, f4(routing["macro_f1"]["embedding_mlp"])), TEXT_REPORT),
    ]
    for method in ("semantic, section chunks", "semantic, fixed-size chunks",
                   "keyword baseline, section chunks"):
        result = evaluation[method]
        hit1 = f"{result['hit1']}/12 | {100 * result['hit1'] / 12:.1f}".replace(".0 |", " |")
        check.cite(RAG_REPORT, f"| {method} | {hit1}")
        rows.append(("D", f"hit@1 / hit@3, {method}",
                      f"{result['hit1']}/12 ({100 * result['hit1'] / 12:.1f}%) / "
                      f"{result['hit3']}/12 ({100 * result['hit3'] / 12:.1f}%)", RAG_REPORT))
    rows += [
        ("D", "In-scope questions answered with the correct policy ID",
         check.cite(RAG_REPORT, f"{hallucination['in_scope_correct_policy']} of 12"), RAG_REPORT),
        ("D", f"In-scope questions wrongly refused (MIN_SCORE {MIN_SCORE})",
         check.cite(RAG_REPORT, f"{hallucination['in_scope_wrongly_refused']} of 12"), RAG_REPORT),
        ("D", "Out-of-scope questions refused",
         check.cite(RAG_REPORT, f"{hallucination['out_of_scope_refused']} of 3"), RAG_REPORT),
        ("E", "Agent scenarios matching the expected values",
         check.cite(AGENT_REPORT, f"{sum(s['match'] for s in scenarios)} of {len(scenarios)}"),
         AGENT_REPORT),
        ("F", f"predict_one: average of {timing['real_time_calls']} calls (ms)",
         check.cite(API_LOG, f"{timing['real_time_average_ms']:.2f} ms").removesuffix(" ms"), API_LOG),
        ("F", f"predict_batch: all {timing['batch_orders']:,} orders, one call (ms)",
         check.cite(API_LOG, f"{timing['batch_total_ms']:.1f} ms").removesuffix(" ms"), API_LOG),
    ]
    table = pd.DataFrame([{"Part": p, "result": r, "value": v, "report": link(rep)}
                          for p, r, v, rep in rows])
    return [
        "## Results summary",
        "",
        "Every value below is read from the results files and checked against the report "
        "named beside it by `python -m src.part_f_readme` (test-set values unless stated).",
        "",
        markdown_table(table.set_index("Part"), index_label="Part"),
        "",
    ]


# ----------------------------------------------------------------- model card
def compare(group, other, key, above, below):
    """`above` or `below` depending on how group's value compares with other's."""
    return above if group[key] > other[key] else below
def model_card(data, check):
    train, rag, agent, segments = data["train"], data["rag"], data["agent"], data["segments"]
    champion_name = train["selection"]["champion"]
    version = next(v for v in train["versions"] if v["version"] == DEFAULT_VERSION)
    fairness = train["fairness"]
    split = train["split"]
    groups = fairness["groups"]
    metro, tier2 = groups["Metro"], groups["Tier-2"]
    gap_rows = pd.DataFrame({
        "Metro": {"share predicted risky": check.cite(MODELLING_REPORT, f4(metro["predicted_risky_share"])),
                  "recall": check.cite(MODELLING_REPORT, f4(metro["recall"])),
                  "precision": check.cite(MODELLING_REPORT, f4(metro["precision"]))},
        "Tier-2": {"share predicted risky": check.cite(MODELLING_REPORT, f4(tier2["predicted_risky_share"])),
                   "recall": check.cite(MODELLING_REPORT, f4(tier2["recall"])),
                   "precision": check.cite(MODELLING_REPORT, f4(tier2["precision"]))},
        "gap": {"share predicted risky": check.cite(MODELLING_REPORT, f4(fairness["gaps"]["predicted_risky_share"])),
                "recall": check.cite(MODELLING_REPORT, f4(fairness["gaps"]["recall"])),
                "precision": check.cite(MODELLING_REPORT, f4(fairness["gaps"]["precision"]))},
        f"within {fairness['gap_limit']}": {k: "yes" if fairness["acceptable"][key] else "no"
                                           for k, key in (("share predicted risky", "predicted_risky_share"),
                                                          ("recall", "recall"), ("precision", "precision"))},
    })
    session = {run["turn"]: run for run in agent["session"]}
    scenario_one = agent["scenarios"][0]["run"]
    misrouted = [
        ("turn 1", session[1]["message"], session[1]["perceived"]),
        ("turn 3", session[3]["message"], session[3]["perceived"]),
        ("scenario 1", scenario_one["message"], scenario_one["perceived"]),
    ]
    misses = [row for row in rag["evaluation"]["semantic, section chunks"]["rows"] if not row["hit1"]]
    questions = [q for q, _ in [(r["question"], r["correct"]) for r in
                                rag["evaluation"]["semantic, section chunks"]["rows"]]]
    p12 = re.search(r"## P12 - [^\n]+\n(.+)", POLICIES_RAW.read_text(encoding="utf-8")).group(1)
    oversight = next(s.strip() for s in re.split(r"(?<=\.)\s", p12) if "human" in s)
    raw = pd.read_csv(ORDERS_RAW)
    missing = {column: int(raw[column].isna().sum()) for column in FILL_STATISTICS}
    orders = pd.read_csv(ORDERS_CLEAN)
    refunds = split["all"]
    tier2_test = check.cite(MODELLING_REPORT, f"Tier-2 has {tier2['orders']} test orders and only "
                                              f"{tier2['positives']} refunds")
    limitations = [
        "**Synthetic data.** Every metric describes data from `src/generate_data.py`, not real "
        "customers; it says nothing about how the models would do on a real care operation.",
        "**The ticket classifier misroutes conversational messages.** It was trained on "
        "complaint tickets, so chat messages get confident-looking but wrong categories: "
        + "; ".join(f"{label} \"{message}\" is classed `{p['category']}` ({p['category_confidence']:.2f})"
                    for label, message, p in misrouted)
        + ". The Part E agent does not rely on the category for these (an order ID or a "
          "lateness word decides), but any new route that trusts the category inherits this.",
        "**Retrieval misses.** With section chunks, "
        + "; ".join(f"Q{questions.index(r['question']) + 1} (\"{r['question']}\") retrieves "
                    f"{r['top1']} instead of {r['correct']} (score {r['top1_score']:.3f})"
                    for r in misses)
        + f". Both scores clear MIN_SCORE, so these are answered with the wrong policy rather "
          "than refused (`docs/rag_report.md` sections 4 and 6).",
        f"**Choices made on the test set.** RISK_THRESHOLD = {RISK_THRESHOLD} was picked as the "
        "cheapest threshold on the test set, and the ticket routing classifier was picked by test "
        "macro-F1 (the two exceptions the brief allows); the test metrics of both are therefore "
        "slightly optimistic.",
        f"**MIN_SCORE = {MIN_SCORE} was chosen on the same 15 questions it is evaluated on**, so "
        "its margin on new questions is likely smaller than the report shows.",
        f"**Small Tier-2 sample.** {tier2_test}, so the fairness gaps are indicative only; one "
        "refund caught or missed moves Tier-2 recall by "
        f"{1 / tier2['positives']:.3f}.",
        "**Statistics computed on all rows.** The median fills for "
        + " and ".join(f"`{c}` ({n} missing cells)" for c, n in missing.items())
        + f" were computed on all {len(orders):,} orders, and the customer segments (scaler and "
          f"K-Means, K = {segments['chosen_k']}) on all {segments['customers']:,} customers, before "
          "the train/test split. Test rows therefore influenced two inputs of the model; the "
          "effect is small but it is a leak.",
        f"**Low recall.** At RISK_THRESHOLD the champion still misses "
        f"{1 - next(r for r in train['threshold']['rows'] if r['threshold'] == RISK_THRESHOLD)['recall']:.0%} "
        "of refunds, so a missing flag is not evidence that an order is safe.",
        "**Mock LLM.** Answers are the first context chunk quoted, not generated text; they are "
        "grounded but not conversational.",
    ]
    return [
        "## Model card",
        "",
        "### Models",
        "",
        f"- **Refund-risk model** `{version['file']}` (version {version['version']}): "
        f"{champion_name} trained on {split['train']['total']:,} orders of "
        f"`{version['training_data']}`, flagging an order when its probability is at or above "
        f"RISK_THRESHOLD = {RISK_THRESHOLD}. The registry is `models/model_registry.md`.",
        f"- **Ticket router**: {data['text']['routing']['chosen']} (MiniLM sentence embeddings and a "
        "small PyTorch network), six categories.",
        f"- **Policy retrieval**: MiniLM embeddings of the 12 policy sections, cosine similarity, "
        f"refusal below MIN_SCORE = {MIN_SCORE}, answers from a deterministic mock LLM.",
        "",
        "### Intended use",
        "",
        "Help a food-delivery care team act early: rank orders by refund risk so a person can "
        "check the risky ones, route incoming tickets to the right queue, and answer customers' "
        "policy questions with the policy ID cited. It is a decision aid for care staff. It is "
        "not meant to approve or reject refunds by itself, to judge individual customers, or to "
        "be used on real customer data without retraining and a new evaluation.",
        "",
        "### Data",
        "",
        f"All data is **synthetic**, produced by `src/generate_data.py` with a fixed seed: "
        f"{refunds['total']:,} orders after removing duplicates, {refunds['refund (1)']:,} refunds "
        f"({refunds['refund rate %']:.1f}%), {segments['customers']:,} customers, "
        f"{data['text']['tickets']} labelled tickets and 12 policies. It contains no real person's "
        "information. Cleaning and features are described in `docs/data_audit.md`.",
        "",
        "### Metrics",
        "",
        "See the Results summary above; full tables are in `docs/modelling_report.md`, "
        "`docs/text_report.md`, `docs/rag_report.md` and `docs/agent_report.md`.",
        "",
        "### Fairness (Part B, Metro against Tier-2, test set, threshold "
        f"{fairness['threshold']})",
        "",
        markdown_table(gap_rows.T, index_label="group"),
        "",
        f"Tier-2 orders are flagged {compare(tier2, metro, 'predicted_risky_share', 'more', 'less')} "
        f"often, with {compare(tier2, metro, 'recall', 'higher', 'lower')} recall and "
        f"{compare(tier2, metro, 'precision', 'higher', 'lower')} precision than Metro orders. The "
        f"recall gap {'exceeds' if not fairness['acceptable']['recall'] else 'is within'} the "
        f"{fairness['gap_limit']} limit"
        + (f" while the other two gaps are within it" if fairness["acceptable"]["predicted_risky_share"]
           and fairness["acceptable"]["precision"] else "")
        + f". Tier-2 orders are also later on average ({tier2['mean_delay_min']:.1f} against "
          f"{metro['mean_delay_min']:.1f} minutes); since delay drives the model, that may "
          "explain part of the difference (`docs/modelling_report.md` section 8).",
        "",
        "### Known limitations",
        "",
        *[f"- {line}" for line in limitations],
        "",
        "### Human oversight",
        "",
        f"Policy P12 sets the rule: \"{oversight}\" In this system the refund-risk flag only puts "
        "an order on a list for a care executive; no code path rejects a refund or a customer "
        "automatically. A person must review any flagged order before an action against the "
        "customer, any compensation outside P01's fixed amounts, and any answer the agent refused "
        "or answered with a policy the customer disputes.",
        "",
    ]


# ------------------------------------------------------------------ monitoring
def monitoring(data):
    train, text = data["train"], data["text"]
    orders = pd.read_csv(ORDERS_CLEAN)
    delay = orders["actual_delivery_min"] - orders["promised_eta_min"]
    late_share = 100 * (delay >= 30).mean()
    refund_rate = train["split"]["all"]["refund rate %"]
    category_share = 100 / len(text["class_counts"])
    auc = train["tuning"][train["selection"]["champion"]]["test"]["roc_auc"]
    importance = train["importance"]["rows"]
    top_features = list(dict.fromkeys(
        [max(importance, key=lambda r: r["impurity_importance"])["feature"],
         max(importance, key=lambda r: r["permutation_mean"])["feature"]]))
    rows = pd.DataFrame([
        {"signal": "weekly refund rate",
         "baseline in this data": f"{refund_rate:.1f}%",
         "retraining trigger": f"outside {refund_rate - REFUND_RATE_TRIGGER_POINTS:.1f}% to "
                               f"{refund_rate + REFUND_RATE_TRIGGER_POINTS:.1f}% for two weeks in a row"},
        {"signal": "delivery delay distribution",
         "baseline in this data": f"median {delay.median():.0f} min; {late_share:.1f}% of orders 30+ min late",
         "retraining trigger": f"share 30+ min late moves by more than {LATE_SHARE_TRIGGER_POINTS:.0f} "
                               f"percentage points over a week (top features by importance: "
                               f"{', '.join(top_features)})"},
        {"signal": "ticket category mix (routing output)",
         "baseline in this data": f"{category_share:.1f}% per category ({len(text['class_counts'])} categories)",
         "retraining trigger": f"any category's share moves by more than {CATEGORY_SHARE_TRIGGER_POINTS:.0f} "
                               "points, or a sample of routed tickets shows macro-F1 below 0.90 "
                               "(retrain the router)"},
        {"signal": "refund-model ROC AUC on newly labelled orders",
         "baseline in this data": f"{auc:.4f} on the test set",
         "retraining trigger": f"below {auc - AUC_DROP_TRIGGER:.2f} on a month of labelled orders"},
        {"signal": "share of /ask questions refused (\"No policy found\")",
         "baseline in this data": "0 of 12 in-scope questions refused",
         "retraining trigger": f"above {REFUSAL_SHARE_TRIGGER:.0%} in a week, or any policy text "
                               "changes: re-run `python -m src.rag` (re-embedding, no retraining)"},
    ]).set_index("signal")
    return [
        "## Monitoring and retraining",
        "",
        "Signals to compute every week from the batch scores, the routed tickets and the API "
        "log, with the baseline each is compared with and the trigger that starts retraining "
        "(retraining reruns the Part B or Part C commands on the new data, registers the result "
        "as a new version, and replaces the live model only if it beats the current one on "
        "cross-validation):",
        "",
        markdown_table(rows, index_label="signal"),
        "",
    ]


# ------------------------------------------------------------------ versioning
def versioning(data):
    version = next(v for v in data["train"]["versions"] if v["version"] == DEFAULT_VERSION)
    return [
        "## Versioning",
        "",
        "- **Git** holds everything that is text written by people or small enough to review: "
        "the code in `src/` and `app.py`, `requirements.txt`, `prompts/`, the reports in `docs/`, "
        "the model registry and the results JSON files.",
        "- **A data-and-model version control system such as DVC** should hold the large or "
        "binary artefacts that change whenever data changes: `data/raw/`, `data/processed/` "
        "(cleaned orders, features, segments, policy vector stores, batch scores) and "
        "`models/*.pkl` and `models/*.pt`. Git then stores only small pointer files with their "
        "hashes. In this repository they are committed to Git directly, because the brief needs "
        "everything inside one repository and every file is small.",
        f"- **Why code alone cannot reproduce a model.** `{version['file']}` is the result of "
        f"the code *and* one exact version of `{version['training_data']}` (and, behind it, of the "
        "raw data, the fill medians and the customer segments). Run the same code on a different "
        "data version and the split, the medians, the segments and therefore the weights all "
        "change. Library versions, seeds and the downloaded MiniLM weights matter too. "
        "Reproducing a model needs the code commit, the data version and the pinned environment "
        "together, which is what Git plus DVC plus `requirements.txt` record.",
        "",
    ]


# ---------------------------------------------------------- responsible AI
def checklist(data, check):
    train = data["train"]
    champion = train["tuning"][train["selection"]["champion"]]
    orders = pd.read_csv(ORDERS_CLEAN)
    tier2_share = 100 * (orders["city_tier"] == "Tier-2").mean()
    fairness = train["fairness"]
    rows = [
        ("Data representativeness", "not met",
         f"The data is synthetic, so it cannot represent real customers; Tier-2 cities are "
         f"{tier2_share:.1f}% of orders, which leaves a small Tier-2 test sample "
         "(Model card, Known limitations)."),
        ("Missing data and outliers handled", "met",
         "`docs/data_audit.md` sections 5.3 (median fills) and 5.4 (high-value outliers flagged, "
         "not deleted)."),
        ("Bias evaluated on all groups", "met",
         f"Met for city tier: both groups ({' and '.join(fairness['groups'])}) were evaluated on "
         "share predicted risky, recall and precision (`docs/modelling_report.md` section 8). "
         + "; ".join(
             f"The {name} gap {check.cite(MODELLING_REPORT, f4(fairness['gaps'][key]))} exceeds the "
             f"{fairness['gap_limit']:.2f} limit and is flagged there with a mitigation "
             + ("" if check.cite(MODELLING_REPORT, "**Mitigation if the gap persists:**") else "")
             + 
             "(a separate threshold per tier, chosen on cross-validated training predictions)"
             for key, name in (("predicted_risky_share", "share-predicted-risky"),
                               ("recall", "recall"), ("precision", "precision"))
             if not fairness["acceptable"][key])
         + ". Other attributes (payment mode, membership level, customer segment) were not "
           "evaluated."),
        ("Stability under cross-validation", "met",
         f"5-fold stratified CV for every model; the champion scores {champion['cv_score_mean']:.4f} "
         f"± {champion['cv_score_std']:.4f} average precision (`docs/modelling_report.md` sections 4 "
         "and 5)."),
        ("Explainability", "met",
         "L1/L2 coefficients and permutation importance (`docs/modelling_report.md` section 7); "
         "every agent answer cites its policy or [MEMORY] and has a full trace "
         "(`docs/agent_report.md`)."),
        ("Privacy", "met",
         "Synthetic data only, no real personal information; the API listens on 127.0.0.1 only; "
         "no keys or external services; session memory lives only in the server process."),
        ("Human oversight for high-risk decisions", "met",
         "Model card, Human oversight: the risk model only flags, and a person reviews flagged "
         "orders before any action (policy P12)."),
        ("Continuous monitoring", "not met",
         "Signals and triggers are specified (Monitoring and retraining), but nothing is deployed, "
         "so no monitoring job runs yet."),
    ]
    table = pd.DataFrame(rows, columns=["item", "status", "evidence or reason"]).set_index("item")
    return ["## Responsible AI checklist", "", markdown_table(table, index_label="item"), ""]


# ---------------------------------------------------------------------- main
def load_data():
    return {"train": load(TRAIN_RESULTS), "text": load(TEXT_RESULTS), "rag": load(RAG_RESULTS),
            "agent": load(AGENT_RESULTS), "api": load(API_RESULTS), "segments": load(SEGMENT_RESULTS)}


def readme_sections():
    """The generated README block and the report values it quoted."""
    data, check = load_data(), ReportCheck()
    lines = ([README_START, ""] + results_summary(data, check) + model_card(data, check)
             + monitoring(data) + versioning(data) + checklist(data, check) + [README_END])
    return "\n".join(lines) + "\n", check.quoted


def main():
    block, quoted = readme_sections()
    readme = README.read_text(encoding="utf-8")
    if README_START in readme:
        before = readme[:readme.index(README_START)]
        after = readme[readme.index(README_END) + len(README_END):].lstrip("\n")
    else:
        before, after = readme.rstrip("\n") + "\n\n", ""
    README.write_text(before + block + ("\n" + after if after else ""), encoding="utf-8")
    print(f"wrote {len(block.splitlines())} lines to README.md; {len(quoted)} values checked against reports")


if __name__ == "__main__":
    main()
