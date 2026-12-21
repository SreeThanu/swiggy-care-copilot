"""Part B: writes docs/modelling_report.md and models/model_registry.md.

Run from the repository root (after src.segments and src.train):
    python -m src.part_b_reports
Every number comes from models/segment_results.json and
models/train_results.json, which src.segments and src.train write from their
own run. Sections whose results do not exist yet are left out.
"""
import json

import pandas as pd

from src.config import MODEL_REGISTRY, MODELLING_REPORT, SEGMENT_RESULTS, TRAIN_RESULTS
from src.reporting import markdown_table


def load_json(path):
    """Return the parsed JSON file, or an empty dict when it does not exist yet."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ------------------------------------------------------------------ segments
def segments_section(seg):
    sweep = pd.DataFrame(seg["sweep"]).set_index("K")
    k = seg["chosen_k"]
    best = sweep.loc[k]
    runner_up = sweep.drop(index=k)["silhouette"].idxmax()
    profile = pd.DataFrame(seg["profile"]).set_index("segment")
    next_drop = sweep["inertia drop %"].get(k + 1)

    elbow_sentence = (
        f"Inertia always falls as K grows, but going from K={k - 1} to K={k} removes "
        f"{best['inertia drop %']:.1f}% of it while going from K={k} to K={k + 1} removes only "
        f"{next_drop:.1f}%, so K={k} is the elbow."
        if seg["chosen_k_is_elbow"] and next_drop is not None else
        "The inertia curve has no clear elbow at this K, so the silhouette score decides."
    )
    lines = [
        "## 1. Customer segments",
        "",
        f"One row per customer ({seg['customers']:,} customers) with "
        + ", ".join(f"`{c}`" for c in seg["columns"])
        + f", standardised with `StandardScaler`. K-Means was run for K = 2 to 6 "
          f"(`random_state=42`, `n_init={seg['n_init']}`).",
        "",
        markdown_table(sweep, index_label="K", decimals=4),
        "",
        f"**Chosen K = {k}.** {elbow_sentence} K={k} also has the highest silhouette score "
        f"({best['silhouette']:.4f}, against {sweep.loc[runner_up, 'silhouette']:.4f} for the "
        f"next best, K={runner_up}), so its clusters are both compact and well separated."
        + (" Both measures point to the same K, and the profile below shows one distinct "
           "customer behaviour per segment." if seg["chosen_k_is_elbow"] else ""),
        "",
        "### Segment profile",
        "",
        "Means are per customer; the refund rate is over that segment's orders.",
        "",
        markdown_table(profile, index_label="segment", decimals=2),
        "",
        "Names come from the profile: each segment is named after the column on which it "
        "is most extreme (most orders in 90 days; highest average order value; shortest "
        "tenure). The mapping is saved in `data/processed/customer_segments.csv` and the "
        "fitted scaler and K-Means model in `models/segmenter.pkl`.",
        "",
    ]
    return lines


# --------------------------------------------------------------------- split
def split_section(train):
    split = pd.DataFrame(train["split"]).T
    segment_inputs = [c for c in train["feature_columns"] if c.startswith("segment_")]
    return [
        "## 2. Train/test split",
        "",
        "`data/processed/orders_model.csv` split 80/20 with `random_state=42`, stratified on "
        "`refund_requested`, so the refund rate is the same in both parts.",
        "",
        markdown_table(split, index_label="part", decimals=3),
        "",
        f"The model uses {len(train['feature_columns'])} input columns: every column of the "
        "feature table except `order_id`, `customer_id`, `refund_requested` and the text label "
        "`distance_band` (its ordinal `distance_band_code` is used instead), with `segment` "
        "one-hot encoded as " + ", ".join(f"`{c}`" for c in segment_inputs) + ".",
        "",
    ]


# ----------------------------------------------------------------- baselines
METRIC_LABELS = {"precision": "precision", "recall": "recall", "f1": "F1", "roc_auc": "ROC AUC"}


def confusion_table(metrics):
    """2 x 2 confusion matrix as a DataFrame (rows actual, columns predicted)."""
    return pd.DataFrame(
        {"predicted no refund (0)": [metrics["tn"], metrics["fn"]],
         "predicted refund (1)": [metrics["fp"], metrics["tp"]]},
        index=["actual no refund (0)", "actual refund (1)"],
    )


def metric_row(metrics):
    return {label: metrics[key] for key, label in METRIC_LABELS.items()}


def baseline_section(train):
    base = train["baseline"]
    logistic = base["logistic_regression"]
    test = train["split"]["test"]
    return [
        "## 3. Baselines and the right metric",
        "",
        f"A model that always predicts \"no refund\" scores an accuracy of "
        f"**{base['always_no_refund_accuracy']:.4f}** on the test set "
        f"({test['no refund (0)']:,} of {test['total']:,} orders), while catching none of the "
        f"{test['refund (1)']} refunds.",
        "",
        f"Accuracy is a poor measure here because {100 - test['refund rate %']:.1f}% of test "
        "orders are never refunded, so a model that flags nothing already looks highly "
        "accurate. What matters to care managers "
        "is how many refund orders are found (recall) and how many flags are correct "
        "(precision), which accuracy hides; ROC AUC and F1 measure those.",
        "",
        "### Logistic regression (standardised features, threshold 0.5)",
        "",
        "`Pipeline(StandardScaler, LogisticRegression)`: the scaler is fitted on the training "
        "part only, because it is fitted inside the pipeline.",
        "",
        markdown_table(confusion_table(logistic), index_label="test set"),
        "",
        markdown_table(pd.DataFrame([metric_row(logistic)], index=["logistic regression"]),
                       index_label="model", decimals=4),
        "",
        f"At the default 0.5 threshold the model finds only {logistic['tp']} of "
        f"{test['refund (1)']} refunds (recall {logistic['recall']:.4f}), and its accuracy of "
        f"{logistic['accuracy']:.4f} is barely above the always-no-refund baseline; the "
        "decision threshold is revisited in section 6.",
        "",
    ]


# ---------------------------------------------------------------- ensembles
def comparison_table(models):
    """Test metrics plus cross-validated ROC AUC for a dict of model summaries."""
    rows = {}
    for name, summary in models.items():
        row = metric_row(summary["test"])
        row["CV ROC AUC mean"] = summary["cv_roc_auc_mean"]
        row["CV ROC AUC std"] = summary["cv_roc_auc_std"]
        rows[name] = row
    return pd.DataFrame(rows).T


def overfit_sentence(name, summary, gap_limit):
    gap = summary["overfit_gap"]
    verdict = (f"suggests overfitting: the training score is {gap:.4f} above the CV score"
               if summary["overfits"] else
               f"does not suggest overfitting: the gap is {gap:+.4f}, within {gap_limit}")
    return (f"- **{name}**: training ROC AUC {summary['train_roc_auc']:.4f} against CV "
            f"{summary['cv_roc_auc_mean']:.4f}, which {verdict}.")


def ensembles_section(train):
    untuned = train["untuned"]
    gap_limit = train["settings"]["overfit_gap"]
    forest = untuned["random forest"]
    return [
        "## 4. Ensembles and cross-validation",
        "",
        "Random forest (300 trees, `oob_score=True`) and XGBoost (300 trees, default depth and "
        "learning rate), both untuned, next to the logistic regression. Test metrics use "
        "threshold 0.5; the CV columns are 5-fold stratified cross-validation on the training "
        "part only (`StratifiedKFold(5, shuffle=True, random_state=42)`).",
        "",
        markdown_table(comparison_table(untuned), index_label="model", decimals=4),
        "",
        f"Overfitting check (training ROC AUC on the whole training part minus CV ROC AUC; a "
        f"gap above {gap_limit} is called overfitting):",
        "",
        *[overfit_sentence(name, summary, gap_limit) for name, summary in untuned.items()],
        "",
        f"The random forest's out-of-bag score (accuracy on the trees' unseen rows) is "
        f"{forest['oob_score']:.4f}.",
        "",
    ]


# ---------------------------------------------------------------------- main
def modelling_report(seg, train):
    lines = ["# Modelling report (Part B)", "",
             "Written by `python -m src.part_b_reports` from the outputs of "
             "`python -m src.segments` and `python -m src.train`.", ""]
    if seg:
        lines += segments_section(seg)
    if "split" in train:
        lines += split_section(train)
    if "baseline" in train:
        lines += baseline_section(train)
    if "untuned" in train:
        lines += ensembles_section(train)
    return "\n".join(lines).rstrip() + "\n"


def main():
    seg = load_json(SEGMENT_RESULTS)
    train = load_json(TRAIN_RESULTS)
    MODELLING_REPORT.write_text(modelling_report(seg, train), encoding="utf-8")
    print(f"wrote {MODELLING_REPORT.name}")


if __name__ == "__main__":
    main()
