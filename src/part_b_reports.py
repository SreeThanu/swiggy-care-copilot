"""Part B: writes docs/modelling_report.md and models/model_registry.md.

Run from the repository root (after src.segments and src.train):
    python -m src.part_b_reports
Every number comes from models/segment_results.json and
models/train_results.json, which src.segments and src.train write from their
own run. Sections whose results do not exist yet are left out.
"""
import json

import pandas as pd
import sklearn

from src.config import MODEL_REGISTRY, MODELLING_REPORT, SEGMENT_RESULTS, TRAIN_RESULTS
from src.predict import RISK_THRESHOLD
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


# -------------------------------------------------------------------- tuning
def params_text(params):
    return ", ".join(f"`{key}={value}`" for key, value in params.items())


def tuning_section(train):
    tuning = train["tuning"]
    selection = train["selection"]
    forest, booster = tuning["tuned random forest"], tuning["tuned XGBoost"]
    grid_shape = " x ".join(str(len(v)) for v in tuning["forest_grid"].values())

    search_table = pd.DataFrame({
        "tuned random forest": {
            "search": "GridSearchCV",
            "combinations evaluated": forest["combinations_evaluated"],
            "model fits (x5 folds)": forest["fits"],
            "CV average precision": forest["cv_score_mean"],
            "CV std": forest["cv_score_std"],
        },
        "tuned XGBoost": {
            "search": f"RandomizedSearchCV (n_iter={tuning['xgboost_n_iter']})",
            "combinations evaluated": booster["combinations_evaluated"],
            "model fits (x5 folds)": booster["fits"],
            "CV average precision": booster["cv_score_mean"],
            "CV std": booster["cv_score_std"],
        },
    }).T

    test_table = pd.DataFrame({name: metric_row(tuning[name]["test"])
                               for name in ["tuned random forest", "tuned XGBoost"]}).T

    scores = pd.Series(selection["cv_scores"]).sort_values(ascending=False)
    champion = selection["champion"]
    runner_up = scores.index[1]
    margin = scores.iloc[0] - scores.iloc[1]
    champion_std = (booster["cv_score_std"] if champion == "tuned XGBoost" else
                    forest["cv_score_std"] if champion == "tuned random forest" else
                    train["untuned"][champion]["cv_average_precision_std"])

    def grid_lines(grid):
        return [f"- `{key}`: {', '.join(str(v) for v in values)}" for key, values in grid.items()]

    return [
        "## 5. Tuning",
        "",
        f"**Scoring metric: `{tuning['scoring']}`** (average precision, the area under the "
        "precision-recall curve). With only about one refund in ten orders, ROC AUC is "
        "flattered by the many easy no-refund orders; average precision rewards ranking the "
        "refund orders at the top of the list, which is what a care team working down a "
        "risk-ordered list needs, and it does not depend on any one threshold.",
        "",
        "Both searches use the same 5-fold stratified CV on the training part.",
        "",
        f"Random forest grid ({grid_shape} = {forest['combinations_evaluated']} combinations, "
        "300 trees, `oob_score=True`):",
        "",
        *grid_lines(tuning["forest_grid"]),
        "",
        f"XGBoost search space ({tuning['xgboost_space_size']:,} possible combinations, of which "
        f"the randomized search samples {booster['combinations_evaluated']} with "
        "`random_state=42`):",
        "",
        *grid_lines(tuning["xgboost_space"]),
        "",
        markdown_table(search_table, index_label="model", decimals=4),
        "",
        f"The grid evaluates every one of its {forest['combinations_evaluated']} combinations; "
        f"the randomized search evaluates {booster['combinations_evaluated']} of "
        f"{tuning['xgboost_space_size']:,}.",
        "",
        f"- Best random forest: {params_text(forest['best_params'])}",
        f"- Best XGBoost: {params_text(booster['best_params'])}",
        "",
        "Test-set metrics of each `best_estimator_` (threshold 0.5):",
        "",
        markdown_table(test_table, index_label="model", decimals=4),
        "",
        "### Champion",
        "",
        "All five candidates ranked by CV average precision on the same training folds:",
        "",
        markdown_table(scores.rename("CV average precision").to_frame(), index_label="model",
                       decimals=4),
        "",
        f"**The champion is the {champion}, picked by its cross-validated score, not by test "
        f"score.** Its lead over the {runner_up} is {margin:.4f}"
        + (f", smaller than its own fold standard deviation ({champion_std:.4f}), so the two "
           "are close; the rule fixed in advance (highest CV score wins) still decides."
           if margin < champion_std else
           f", larger than its fold standard deviation ({champion_std:.4f}).")
        + f" The best untuned baseline by the same rule is the {selection['best_untuned']}.",
        "",
        "### Confusion counts and metrics of every model (test set, threshold 0.5)",
        "",
        markdown_table(all_models_table(train), index_label="model", decimals=4),
        "",
    ]


def all_models_table(train):
    """TP, FP, FN, TN and the four metrics for the three untuned and two tuned models."""
    summaries = {**train["untuned"],
                 **{name: train["tuning"][name] for name in ["tuned random forest", "tuned XGBoost"]}}
    rows = {}
    for name, summary in summaries.items():
        test = summary["test"]
        rows[name] = {"TP": test["tp"], "FP": test["fp"], "FN": test["fn"], "TN": test["tn"],
                      **metric_row(test)}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------- threshold
def threshold_section(train):
    threshold = train["threshold"]
    fp_cost, fn_cost = threshold["false_positive_cost_inr"], threshold["false_negative_cost_inr"]
    table = pd.DataFrame(threshold["rows"]).set_index("threshold")[
        ["tp", "fp", "fn", "tn", "precision", "recall", "f1", "cost_inr"]]
    table.columns = ["TP", "FP", "FN", "TN", "precision", "recall", "F1", "total cost (INR)"]
    table.index = [f"{t:.1f}" for t in table.index]
    cheapest = threshold["cheapest"]
    cheapest_row = table.loc[f"{cheapest:.1f}"]
    break_even = fp_cost / (fp_cost + fn_cost)
    table_thresholds = [row["threshold"] for row in threshold["rows"]]
    return [
        "## 6. Decision threshold with a cost",
        "",
        f"Champion: {train['selection']['champion']}. Each false positive costs INR {fp_cost} "
        f"(a proactive check on an order that would not have been refunded) and each false "
        f"negative costs INR {fn_cost} (a refund that was not prevented): "
        f"cost = {fp_cost} x FP + {fn_cost} x FN, on the {train['split']['test']['total']} "
        "test orders.",
        "",
        markdown_table(table, index_label="threshold", decimals=4),
        "",
        f"**Cheapest threshold: {cheapest}** (total cost INR {int(cheapest_row['total cost (INR)']):,}). "
        f"`src/predict.py` has `RISK_THRESHOLD = {RISK_THRESHOLD}`"
        + (", which matches." if RISK_THRESHOLD == cheapest else
           ", which DOES NOT match and must be updated."),
        "",
        f"Because a missed refund costs {fn_cost / fp_cost:.0f} times as much as an "
        f"unnecessary check, flagging pays off for any order whose refund probability is above "
        f"{fp_cost} / ({fp_cost} + {fn_cost}) = {break_even:.3f}"
        + (", below every candidate, so the lowest candidate threshold is the cheapest."
           if break_even < min(table_thresholds) and cheapest == min(table_thresholds) else "."),
        "",
        "**Limitation:** this threshold was chosen on the test set, as the brief specifies, so "
        "the test cost at that threshold is an optimistic estimate of the cost on new orders; "
        "a cleaner choice would use cross-validated predictions on the training part.",
        "",
    ]


# ------------------------------------------------------------ interpretation
# Columns that describe how late the order was or how good the restaurant is:
# the operational causes a care manager would expect to drive refunds.
DELIVERY_AND_QUALITY_FEATURES = {"delay_min", "delay_ratio", "actual_delivery_min",
                                 "restaurant_rating"}


def code_list(names):
    return ", ".join(f"`{name}`" for name in names) if names else "none"


def regularization_section(train):
    reg = train["regularization"]
    coefficients = pd.DataFrame(reg["coefficients"]).T
    removed = reg["removed_by_l1"]
    removed_table = coefficients.loc[removed] if removed else coefficients.head(0)
    summary = pd.DataFrame({name: {"coefficients": len(coefficients),
                                   "exactly zero": reg[name]["zero_coefficients"],
                                   "test ROC AUC": reg[name]["test_roc_auc"]}
                            for name in ["L2", "L1"]}).T

    imp = train["importance"]
    rows = pd.DataFrame(imp["rows"]).set_index("feature")
    top_names = list(rows.index)
    leaders = [name for name in top_names[:4] if name in DELIVERY_AND_QUALITY_FEATURES]
    no_signal = [name for name in top_names if rows.loc[name, "no_real_signal"]]
    with_signal = [name for name in top_names if not rows.loc[name, "no_real_signal"]]
    table = rows[["impurity_importance", "permutation_mean", "permutation_std", "no_real_signal"]]
    table.columns = ["impurity importance", "permutation importance (mean ROC AUC drop)",
                     "permutation std", "no real signal"]

    business_sense = (
        f"Yes: the top of the list ({code_list(leaders)}) is how late the order was and how good "
        "the restaurant is, the operational failures that make customers ask for money back."
        + (" Customer descriptors (age, city tier) are not in the top ten, which fits a refund "
           "being triggered by what went wrong with this order rather than by who ordered it."
           if not any(name == "customer_age" or name.startswith("city_tier") for name in top_names)
           else "")
        if len(leaders) >= 3 else
        f"Only partly: the top features are {code_list(top_names[:4])}, and not all of them are "
        "plausible operational causes of a refund."
    )
    return [
        "## 7. Regularization and interpretation",
        "",
        f"### L1 versus L2 logistic regression",
        "",
        f"Same standardised training data and the same strength `alpha={reg['alpha']}` for both, "
        f"solver **`{reg['solver']}`**.",
        "",
        f"**Reading this against the brief's `C` and `liblinear`:** scikit-learn "
        f"{sklearn.__version__} (used here) removed the `penalty` argument of "
        "`LogisticRegression` and deprecated `C` in favour of `alpha`, where `alpha = 1/C`, so "
        f"`alpha={reg['alpha']}` is the same strength as `C={1 / reg['alpha']}`; L1 is now "
        "selected with `l1_ratio=1.0` (and L2 with `l1_ratio=0.0`). The default `lbfgs` solver "
        "still cannot fit L1 and `liblinear` is deprecated in this version, so the L1-capable "
        f"`{reg['solver']}` solver is used for both fits.",
        "",
        markdown_table(summary, index_label="penalty", decimals=4),
        "",
        f"L1 sets {len(removed)} coefficients exactly to zero, removing {code_list(removed)}. "
        "L2 shrinks coefficients but leaves every one non-zero.",
        "",
        markdown_table(removed_table, index_label="feature removed by L1", decimals=4),
        "",
        "L1 removing a feature means it adds little once the others are known, not that it is "
        "useless on its own: correlated columns are the first to go"
        + (" (for example `promised_eta_min`, whose information `delay_ratio` and "
           "`delivery_distance_km` already carry)." if "promised_eta_min" in removed else "."),
        "",
        "### Random forest importance",
        "",
        f"Out-of-bag score (accuracy on each tree's unseen training rows): "
        f"{imp['oob_score_tuned']:.4f} for the tuned random forest, "
        f"{imp['oob_score_untuned']:.4f} for the untuned one. The importances below are for the "
        f"tuned random forest. Permutation importance is measured on the test set with "
        f"`scoring=\"roc_auc\"` and {imp['permutation_repeats']} repeats, for reporting only; "
        "nothing is chosen from it.",
        "",
        markdown_table(table, index_label="feature", decimals=4),
        "",
        f"**Do the top features make business sense?** {business_sense}",
        "",
        f"**No real signal** (mean permutation importance not more than two standard deviations "
        f"above zero): {code_list(no_signal)}. Shuffling them does not lower test ROC AUC, so "
        "their impurity importance comes from the forest splitting on many-valued numeric "
        "columns, not from information about refunds. The features that do carry signal are "
        f"{code_list(with_signal)}.",
        "",
    ]


# ------------------------------------------------------------------ fairness
FAIRNESS_MEASURES = {
    "predicted_risky_share": "share predicted risky (demographic parity)",
    "recall": "recall (equalized odds)",
    "precision": "precision",
}


def fairness_section(train):
    fair = train["fairness"]
    groups = pd.DataFrame(fair["groups"]).T[
        ["orders", "positives", "predicted_risky", "predicted_risky_share", "recall", "precision",
         "mean_delay_min"]]
    groups.columns = ["test orders", "positives (refunds)", "predicted risky",
                      "share predicted risky", "recall", "precision", "mean delay (min)"]
    later = max(["Metro", "Tier-2"], key=lambda g: fair["groups"][g]["mean_delay_min"])
    gaps = pd.DataFrame({
        "Metro": {label: fair["groups"]["Metro"][key] for key, label in FAIRNESS_MEASURES.items()},
        "Tier-2": {label: fair["groups"]["Tier-2"][key] for key, label in FAIRNESS_MEASURES.items()},
        "absolute gap": {label: fair["gaps"][key] for key, label in FAIRNESS_MEASURES.items()},
        "acceptable?": {label: "yes" if fair["acceptable"][key] else "no"
                        for key, label in FAIRNESS_MEASURES.items()},
    })
    tier2 = fair["groups"]["Tier-2"]
    one_order_recall = 1 / tier2["positives"] if tier2["positives"] else float("nan")
    higher_recall = max(["Metro", "Tier-2"], key=lambda g: fair["groups"][g]["recall"])
    lower_recall = "Metro" if higher_recall == "Tier-2" else "Tier-2"
    higher_share = max(["Metro", "Tier-2"], key=lambda g: fair["groups"][g]["predicted_risky_share"])
    failing = [FAIRNESS_MEASURES[key] for key, ok in fair["acceptable"].items() if not ok]

    verdict = (
        f"Gaps above {fair['gap_limit']} are not accepted. On that rule the "
        + (f"{', '.join(failing)} gap{'s are' if len(failing) > 1 else ' is'} not acceptable"
           if failing else "gaps are all acceptable")
        + "; every other gap is within the limit." if failing else
        f"Gaps above {fair['gap_limit']} are not accepted; all gaps here are within that limit."
    )
    return [
        "## 8. Fairness check (city tier)",
        "",
        f"Champion ({train['selection']['champion']}) on the test set at RISK_THRESHOLD = "
        f"{fair['threshold']}, split by `city_tier_metro`.",
        "",
        markdown_table(groups, index_label="group", decimals=4),
        "",
        markdown_table(gaps, index_label="measure", decimals=4),
        "",
        verdict,
        "",
        f"{higher_share} orders are flagged more often, and the {higher_recall} group has the "
        f"higher recall, so {lower_recall} refunds are the ones more often missed."
        + (f" Part of the difference is real: {later} test orders are on average "
           f"{abs(fair['groups']['Tier-2']['mean_delay_min'] - fair['groups']['Metro']['mean_delay_min']):.1f}"
           f" minutes later, and delay is the strongest refund driver, so a fair model is "
           f"expected to flag them more." if later == higher_share else "")
        + f" **Mitigation if the gap persists:** choose a separate threshold for each tier on "
        f"cross-validated training predictions so that recall is equal (a lower threshold for "
        f"{lower_recall}), and re-check the gaps on fresh data.",
        "",
        f"**These gaps are indicative only.** Tier-2 has {tier2['orders']} test orders and only "
        f"{tier2['positives']} refunds, so a single Tier-2 refund caught or missed moves its "
        f"recall by {one_order_recall:.3f}; a recall gap of {fair['gaps']['recall']:.3f} is about "
        f"{fair['gaps']['recall'] / one_order_recall:.1f} orders' worth.",
        "",
    ]


# ---------------------------------------------------------------- versioning
def registry_table(versions):
    rows = {}
    for entry in versions:
        rows[entry["version"]] = {
            "file name": f"`{entry['file']}`",
            "training data file": f"`{entry['training_data']}`",
            "model": entry["model_name"],
            "model type": entry["model_type"],
            "key hyperparameters": params_text(entry["hyperparameters"]),
            "test ROC AUC": entry["test_roc_auc"],
            "test F1 (threshold 0.5)": entry["test_f1_at_0_5"],
            "CV average precision": entry["cv_average_precision"],
            "date": entry["date"],
        }
    return pd.DataFrame(rows).T


def versioning_section(train):
    return [
        "## 9. Versioning",
        "",
        "`models/model_v1.pkl` is the best untuned baseline and `models/model_v2.pkl` the "
        "champion, both chosen by CV average precision and saved with `joblib`. Each file holds "
        "the fitted model together with its exact list of training feature columns, so "
        "`src/predict.py` reindexes every input to that list. The registry is "
        "`models/model_registry.md`.",
        "",
        markdown_table(registry_table(train["versions"]), index_label="version", decimals=4),
        "",
    ]


def model_registry(train):
    return "\n".join([
        "# Model registry (Part B)",
        "",
        "Written by `python -m src.part_b_reports` from `models/train_results.json`. One row per "
        "saved model version; metrics are on the 20% stratified test set (F1 at threshold 0.5), "
        "and the CV score is 5-fold stratified average precision on the training part. "
        f"The deployed decision threshold is RISK_THRESHOLD = {RISK_THRESHOLD} (`src/predict.py`).",
        "",
        markdown_table(registry_table(train["versions"]), index_label="version", decimals=4),
        "",
    ])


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
    if "tuning" in train:
        lines += tuning_section(train)
    if "threshold" in train:
        lines += threshold_section(train)
    if "regularization" in train:
        lines += regularization_section(train)
    if "fairness" in train:
        lines += fairness_section(train)
    if "versions" in train:
        lines += versioning_section(train)
    return "\n".join(lines).rstrip() + "\n"


def main():
    seg = load_json(SEGMENT_RESULTS)
    train = load_json(TRAIN_RESULTS)
    MODELLING_REPORT.write_text(modelling_report(seg, train), encoding="utf-8")
    print(f"wrote {MODELLING_REPORT.name}")
    if "versions" in train:
        MODEL_REGISTRY.write_text(model_registry(train), encoding="utf-8")
        print(f"wrote {MODEL_REGISTRY.name}")


if __name__ == "__main__":
    main()
