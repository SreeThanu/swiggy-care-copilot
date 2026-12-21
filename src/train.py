"""Part B tasks 2 to 9: train, tune, check and version the refund-risk model.

Run from the repository root (after python -m src.segments):
    python -m src.train
It reads data/processed/orders_model.csv and writes models/train_results.json,
which python -m src.part_b_reports turns into docs/modelling_report.md.
"""
import json
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    GridSearchCV, ParameterGrid, RandomizedSearchCV, StratifiedKFold, cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import (
    MODEL_FILES, ORDERS_MODEL, PROJECT_ROOT, RANDOM_STATE, SEGMENTER, TARGET, TRAIN_RESULTS,
)

TEST_SIZE = 0.20
DEFAULT_THRESHOLD = 0.5
CV_FOLDS = 5
# A training score more than this far above the cross-validated score is
# called overfitting in the report.
OVERFIT_GAP = 0.05

# Tuning. Average precision (the area under the precision-recall curve)
# scores how well refund orders are ranked above the rest, and unlike ROC AUC
# it is not flattered by the many easy no-refund orders.
TUNING_SCORING = "average_precision"
FOREST_GRID = {
    "max_depth": [4, 8, None],
    "min_samples_leaf": [1, 5, 20],
    "max_features": ["sqrt", 0.5],
}
XGBOOST_SEARCH_SPACE = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [2, 3, 4, 5, 6],
    "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5, 10],
    "reg_lambda": [1, 5, 10],
}
XGBOOST_N_ITER = 30

# Decision threshold with a cost (INR).
CANDIDATE_THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
FALSE_POSITIVE_COST_INR = 15    # a proactive check on an order that would not have been refunded
FALSE_NEGATIVE_COST_INR = 120   # a refund that was not prevented

# Regularization comparison. scikit-learn 1.10 sets the penalty with l1_ratio
# (0 = L2, 1 = L1) and its strength with alpha (C is deprecated). The default
# lbfgs solver cannot fit L1, and liblinear is deprecated in 1.10, so both
# fits use saga at the same strength.
REGULARIZATION_ALPHA = 1.0
REGULARIZATION_SOLVER = "saga"
TOP_FEATURES = 10
PERMUTATION_REPEATS = 10

# Fairness: absolute gaps up to this size between Metro and Tier-2 are called
# acceptable in the report (indicative only, given the small Tier-2 sample).
FAIRNESS_GAP_LIMIT = 0.10

# Identifiers, the target and the text label distance_band (its ordinal code
# distance_band_code is kept) never enter the model. segment is replaced by
# its one-hot columns.
NON_FEATURE_COLUMNS = ["order_id", "customer_id", TARGET, "distance_band", "segment"]


# -------------------------------------------------------------- model inputs
def segment_columns(segment_count):
    """Names of the one-hot segment columns, fixed by the number of segments."""
    return [f"segment_{segment}" for segment in range(segment_count)]


def model_inputs(order_model, segment_count):
    """Model input matrix: every feature column plus one-hot segment columns.

    The segment one-hots come from the fixed segment list, not from the values
    present, so a single order gets the same columns as the training table."""
    inputs = order_model.drop(columns=[c for c in NON_FEATURE_COLUMNS if c in order_model.columns])
    for segment, column in enumerate(segment_columns(segment_count)):
        inputs[column] = (order_model["segment"] == segment).astype(int)
    return inputs.astype(float)


def split_orders(inputs, target):
    """80/20 train/test split, stratified on the target, random_state=42."""
    return train_test_split(inputs, target, test_size=TEST_SIZE,
                            stratify=target, random_state=RANDOM_STATE)


def class_counts(target):
    """Count of each class, total and refund rate (percent)."""
    counts = target.value_counts().sort_index()
    return {"no refund (0)": int(counts.get(0, 0)), "refund (1)": int(counts.get(1, 0)),
            "total": int(len(target)), "refund rate %": float(100 * target.mean())}


# ------------------------------------------------------------------- metrics
def metrics_at_threshold(y_true, probabilities, threshold=DEFAULT_THRESHOLD):
    """Confusion counts, accuracy, precision, recall, F1 and ROC AUC.

    An order is predicted risky when its probability is at or above the
    threshold."""
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def refund_probabilities(model, inputs):
    """Predicted probability of refund_requested = 1 for every row."""
    return model.predict_proba(inputs)[:, 1]


# ----------------------------------------------------------------- baselines
def always_no_refund_accuracy(y_test):
    """Accuracy of a model that predicts "no refund" for every order."""
    return float(accuracy_score(y_test, np.zeros(len(y_test), dtype=int)))


def logistic_regression_pipeline():
    """Standardise, then logistic regression. The scaler sits inside the
    pipeline, so it is fitted only on whatever data the pipeline is fitted on
    (the training part, or the training folds during cross-validation)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ])


# ---------------------------------------------------------------- ensembles
def random_forest():
    """Untuned random forest; trees need no scaling. oob_score=True scores each
    tree on the training rows it did not see, a free validation estimate."""
    return RandomForestClassifier(n_estimators=300, oob_score=True,
                                  random_state=RANDOM_STATE, n_jobs=-1)


def xgboost_classifier(**params):
    """XGBoost classifier with fixed seed; params override the defaults."""
    settings = {"n_estimators": 300, "eval_metric": "logloss",
                "random_state": RANDOM_STATE, "n_jobs": 4}
    settings.update(params)
    return XGBClassifier(**settings)


def cv_folds():
    """The 5-fold stratified split of the training part shared by every model."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def cross_validated_scores(model, x_train, y_train):
    """Mean and standard deviation of ROC AUC and average precision over the
    5 stratified folds of the training part."""
    scores = cross_validate(model, x_train, y_train, cv=cv_folds(),
                            scoring=["roc_auc", "average_precision"], n_jobs=1)
    return {
        "cv_roc_auc_mean": float(scores["test_roc_auc"].mean()),
        "cv_roc_auc_std": float(scores["test_roc_auc"].std()),
        "cv_average_precision_mean": float(scores["test_average_precision"].mean()),
        "cv_average_precision_std": float(scores["test_average_precision"].std()),
    }


def evaluate_model(model, x_train, y_train, x_test, y_test):
    """Fit on the training part; return test metrics, CV scores, the training
    ROC AUC and its gap over the cross-validated ROC AUC."""
    summary = cross_validated_scores(model, x_train, y_train)
    model.fit(x_train, y_train)
    summary["test"] = metrics_at_threshold(y_test, refund_probabilities(model, x_test))
    summary["train_roc_auc"] = float(roc_auc_score(y_train, refund_probabilities(model, x_train)))
    summary["overfit_gap"] = summary["train_roc_auc"] - summary["cv_roc_auc_mean"]
    summary["overfits"] = bool(summary["overfit_gap"] > OVERFIT_GAP)
    return summary


# -------------------------------------------------------------------- tuning
def tune_random_forest(x_train, y_train):
    """GridSearchCV over FOREST_GRID with 5-fold stratified CV on the training part."""
    search = GridSearchCV(random_forest(), FOREST_GRID, scoring=TUNING_SCORING,
                          cv=cv_folds(), n_jobs=1, refit=True)
    return search.fit(x_train, y_train)


def tune_xgboost(x_train, y_train):
    """RandomizedSearchCV over XGBOOST_SEARCH_SPACE with a fixed n_iter and seed."""
    search = RandomizedSearchCV(xgboost_classifier(), XGBOOST_SEARCH_SPACE,
                                n_iter=XGBOOST_N_ITER, scoring=TUNING_SCORING,
                                cv=cv_folds(), n_jobs=1, refit=True,
                                random_state=RANDOM_STATE)
    return search.fit(x_train, y_train)


def search_summary(search, x_train, y_train, x_test, y_test):
    """Combinations tried, best parameters, CV score and test metrics of best_estimator_."""
    best = search.best_estimator_
    best_index = search.best_index_
    summary = {
        "combinations_evaluated": int(len(search.cv_results_["params"])),
        "fits": int(len(search.cv_results_["params"]) * CV_FOLDS),
        # numpy scalars become plain int/float so the JSON keeps integers as integers.
        "best_params": {k: (v.item() if hasattr(v, "item") else v)
                        for k, v in sorted(search.best_params_.items())},
        "cv_score_mean": float(search.best_score_),
        "cv_score_std": float(search.cv_results_["std_test_score"][best_index]),
        "test": metrics_at_threshold(y_test, refund_probabilities(best, x_test)),
        "train_roc_auc": float(roc_auc_score(y_train, refund_probabilities(best, x_train))),
    }
    return summary


def choose_by_cv(cv_scores):
    """Name of the model with the highest cross-validated tuning score."""
    return max(cv_scores, key=cv_scores.get)


# ----------------------------------------------------------------- threshold
def threshold_costs(y_true, probabilities, thresholds=CANDIDATE_THRESHOLDS):
    """Confusion counts, precision, recall, F1 and total INR cost per threshold."""
    rows = []
    for threshold in thresholds:
        metrics = metrics_at_threshold(y_true, probabilities, threshold)
        metrics["cost_inr"] = int(FALSE_POSITIVE_COST_INR * metrics["fp"]
                                  + FALSE_NEGATIVE_COST_INR * metrics["fn"])
        rows.append(metrics)
    return rows


def cheapest_threshold(rows):
    """Threshold with the lowest total cost (the lower threshold wins a tie)."""
    return min(rows, key=lambda row: (row["cost_inr"], row["threshold"]))["threshold"]


# ------------------------------------------------------------ interpretation
def regularized_logistic(l1_ratio):
    """Standardised logistic regression with an L2 (l1_ratio=0) or L1
    (l1_ratio=1) penalty of strength REGULARIZATION_ALPHA."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(alpha=REGULARIZATION_ALPHA, l1_ratio=l1_ratio,
                                     solver=REGULARIZATION_SOLVER, max_iter=10000,
                                     random_state=RANDOM_STATE)),
    ])


def compare_regularization(x_train, y_train, x_test, y_test):
    """Fit L2 and L1 logistic regression; count exactly-zero coefficients and
    list the features L1 removes."""
    summary = {"alpha": REGULARIZATION_ALPHA, "solver": REGULARIZATION_SOLVER}
    coefficients = {}
    for name, l1_ratio in [("L2", 0.0), ("L1", 1.0)]:
        pipeline = regularized_logistic(l1_ratio).fit(x_train, y_train)
        coefficients[name] = pd.Series(pipeline[-1].coef_[0], index=x_train.columns)
        summary[name] = {
            "zero_coefficients": int((coefficients[name] == 0).sum()),
            "test_roc_auc": float(roc_auc_score(y_test, refund_probabilities(pipeline, x_test))),
        }
    summary["coefficients"] = pd.DataFrame(coefficients).to_dict(orient="index")
    summary["removed_by_l1"] = [f for f in x_train.columns
                                if coefficients["L1"][f] == 0 and coefficients["L2"][f] != 0]
    return summary


def feature_importances(forest, x_test, y_test):
    """Impurity importance (top TOP_FEATURES) and permutation importance on
    the test set with scoring="roc_auc" for those same features (reporting
    only). A feature carries no real signal when its mean permutation
    importance is not more than two standard deviations above zero."""
    impurity = pd.Series(forest.feature_importances_, index=x_test.columns)
    top = impurity.sort_values(ascending=False).head(TOP_FEATURES)
    permutation = permutation_importance(forest, x_test, y_test, scoring="roc_auc",
                                         n_repeats=PERMUTATION_REPEATS,
                                         random_state=RANDOM_STATE, n_jobs=1)
    columns = list(x_test.columns)
    rows = []
    for feature, importance in top.items():
        position = columns.index(feature)
        mean = float(permutation.importances_mean[position])
        std = float(permutation.importances_std[position])
        rows.append({"feature": feature, "impurity_importance": float(importance),
                     "permutation_mean": mean, "permutation_std": std,
                     "no_real_signal": bool(mean - 2 * std <= 0)})
    return rows


# ------------------------------------------------------------------ fairness
def group_rates(y_true, probabilities, threshold):
    """Sample size, positives, share predicted risky, recall and precision."""
    predicted = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "orders": int(len(y_true)),
        "positives": int(np.sum(y_true)),
        "predicted_risky": int(predicted.sum()),
        "predicted_risky_share": float(predicted.mean()),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
    }


def fairness_by_city_tier(x_test, y_test, probabilities, threshold):
    """Demographic parity (share predicted risky) and equalized odds (recall,
    precision) for Metro and Tier-2, with the absolute gap for each measure."""
    is_metro = x_test["city_tier_metro"].to_numpy() == 1
    probabilities = np.asarray(probabilities)
    y_values = y_test.to_numpy()
    groups = {
        "Metro": group_rates(y_values[is_metro], probabilities[is_metro], threshold),
        "Tier-2": group_rates(y_values[~is_metro], probabilities[~is_metro], threshold),
    }
    # Mean delivery delay per group, to explain part of any difference.
    groups["Metro"]["mean_delay_min"] = float(x_test.loc[is_metro, "delay_min"].mean())
    groups["Tier-2"]["mean_delay_min"] = float(x_test.loc[~is_metro, "delay_min"].mean())
    gaps = {measure: abs(groups["Metro"][measure] - groups["Tier-2"][measure])
            for measure in ["predicted_risky_share", "recall", "precision"]}
    return {"threshold": float(threshold), "groups": groups, "gaps": gaps,
            "gap_limit": FAIRNESS_GAP_LIMIT,
            "acceptable": {measure: bool(gap <= FAIRNESS_GAP_LIMIT) for measure, gap in gaps.items()}}


# ---------------------------------------------------------------- versioning
def key_hyperparameters(name, model, tuning):
    """The hyperparameters worth recording for each saved model."""
    if name.startswith("tuned"):
        return tuning[name]["best_params"]
    estimator = model[-1] if isinstance(model, Pipeline) else model
    keys = {
        "LogisticRegression": ["alpha", "l1_ratio", "solver", "max_iter"],
        "RandomForestClassifier": ["n_estimators", "max_depth", "min_samples_leaf", "max_features"],
        "XGBClassifier": ["n_estimators", "max_depth", "learning_rate"],
    }[type(estimator).__name__]
    params = estimator.get_params()
    settings = {key: params[key] for key in keys}
    if isinstance(model, Pipeline):
        settings["scaling"] = "StandardScaler in pipeline"
    return settings


def save_version(version, name, model, feature_columns, results):
    """Save the model with its feature-column list and metadata via joblib,
    and return the registry entry for it."""
    summary = results["tuning"][name] if name.startswith("tuned") else results["untuned"][name]
    estimator = model[-1] if isinstance(model, Pipeline) else model
    entry = {
        "version": version,
        "file": MODEL_FILES[version].relative_to(PROJECT_ROOT).as_posix(),
        "training_data": ORDERS_MODEL.relative_to(PROJECT_ROOT).as_posix(),
        "model_name": name,
        "model_type": ("Pipeline(StandardScaler, " + type(estimator).__name__ + ")"
                       if isinstance(model, Pipeline) else type(estimator).__name__),
        "hyperparameters": key_hyperparameters(name, model, results["tuning"]),
        "test_roc_auc": summary["test"]["roc_auc"],
        "test_f1_at_0_5": summary["test"]["f1"],
        "cv_average_precision": results["selection"]["cv_scores"][name],
        "date": date.today().isoformat(),
    }
    bundle = {"model": model, "feature_columns": feature_columns, **entry}
    MODEL_FILES[version].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_FILES[version])
    return entry


def main():
    order_model = pd.read_csv(ORDERS_MODEL)
    segmenter = joblib.load(SEGMENTER)
    inputs = model_inputs(order_model, segmenter["k"])
    target = order_model[TARGET].astype(int)
    x_train, x_test, y_train, y_test = split_orders(inputs, target)

    results = {
        "settings": {"test_size": TEST_SIZE, "cv_folds": CV_FOLDS, "overfit_gap": OVERFIT_GAP,
                     "random_state": RANDOM_STATE},
        "feature_columns": list(inputs.columns),
        "split": {"train": class_counts(y_train), "test": class_counts(y_test),
                  "all": class_counts(target)},
    }
    print(f"{len(inputs.columns)} feature columns")
    print(pd.DataFrame(results["split"]).T.to_string())

    # Task 3: baselines
    logistic = logistic_regression_pipeline().fit(x_train, y_train)
    results["baseline"] = {
        "always_no_refund_accuracy": always_no_refund_accuracy(y_test),
        "logistic_regression": metrics_at_threshold(y_test, refund_probabilities(logistic, x_test)),
    }
    print("always-no-refund accuracy", round(results["baseline"]["always_no_refund_accuracy"], 4))
    print("logistic regression", {k: round(v, 4) for k, v in
                                  results["baseline"]["logistic_regression"].items()})

    # Task 4: ensembles and cross-validation
    untuned = {
        "logistic regression": logistic_regression_pipeline(),
        "random forest": random_forest(),
        "XGBoost": xgboost_classifier(),
    }
    results["untuned"] = {name: evaluate_model(model, x_train, y_train, x_test, y_test)
                          for name, model in untuned.items()}
    results["untuned"]["random forest"]["oob_score"] = float(untuned["random forest"].oob_score_)
    for name, summary in results["untuned"].items():
        print(f"{name}: test AUC {summary['test']['roc_auc']:.4f}, "
              f"CV AUC {summary['cv_roc_auc_mean']:.4f} +/- {summary['cv_roc_auc_std']:.4f}, "
              f"CV AP {summary['cv_average_precision_mean']:.4f}, "
              f"train AUC {summary['train_roc_auc']:.4f}")

    # Task 5: tuning
    forest_search = tune_random_forest(x_train, y_train)
    xgboost_search = tune_xgboost(x_train, y_train)
    results["tuning"] = {
        "scoring": TUNING_SCORING,
        "forest_grid": FOREST_GRID,
        "xgboost_space": XGBOOST_SEARCH_SPACE,
        "xgboost_space_size": len(ParameterGrid(XGBOOST_SEARCH_SPACE)),
        "xgboost_n_iter": XGBOOST_N_ITER,
        "tuned random forest": search_summary(forest_search, x_train, y_train, x_test, y_test),
        "tuned XGBoost": search_summary(xgboost_search, x_train, y_train, x_test, y_test),
    }
    results["tuning"]["tuned random forest"]["oob_score"] = float(
        forest_search.best_estimator_.oob_score_)
    for name in ["tuned random forest", "tuned XGBoost"]:
        summary = results["tuning"][name]
        print(f"{name}: {summary['combinations_evaluated']} combos, best {summary['best_params']}, "
              f"CV AP {summary['cv_score_mean']:.4f}, test AUC {summary['test']['roc_auc']:.4f}")

    # Champion and best untuned baseline, both by CV average precision on the
    # same five training folds; test metrics play no part in the choice.
    untuned_cv = {name: s["cv_average_precision_mean"] for name, s in results["untuned"].items()}
    tuned_cv = {name: results["tuning"][name]["cv_score_mean"]
                for name in ["tuned random forest", "tuned XGBoost"]}
    fitted = {**untuned, "tuned random forest": forest_search.best_estimator_,
              "tuned XGBoost": xgboost_search.best_estimator_}
    results["selection"] = {
        "cv_scores": {**untuned_cv, **tuned_cv},
        "best_untuned": choose_by_cv(untuned_cv),
        "champion": choose_by_cv({**untuned_cv, **tuned_cv}),
    }
    champion = fitted[results["selection"]["champion"]]
    print("selection", results["selection"])

    # Task 6: decision threshold with a cost, chosen on the test set (the
    # brief's stated exception; the limitation is written in the report).
    champion_test_probabilities = refund_probabilities(champion, x_test)
    cost_rows = threshold_costs(y_test, champion_test_probabilities)
    results["threshold"] = {
        "false_positive_cost_inr": FALSE_POSITIVE_COST_INR,
        "false_negative_cost_inr": FALSE_NEGATIVE_COST_INR,
        "rows": cost_rows,
        "cheapest": cheapest_threshold(cost_rows),
    }
    for row in cost_rows:
        print(f"threshold {row['threshold']}: FP {row['fp']} FN {row['fn']} cost INR {row['cost_inr']}")
    print("cheapest threshold", results["threshold"]["cheapest"])

    # Task 7: regularization and interpretation. The importances use the
    # tuned random forest, the forest the project would actually keep.
    results["regularization"] = compare_regularization(x_train, y_train, x_test, y_test)
    results["importance"] = {
        "model": "tuned random forest",
        "oob_score_untuned": results["untuned"]["random forest"]["oob_score"],
        "oob_score_tuned": results["tuning"]["tuned random forest"]["oob_score"],
        "permutation_repeats": PERMUTATION_REPEATS,
        "rows": feature_importances(forest_search.best_estimator_, x_test, y_test),
    }
    regularization = results["regularization"]
    print(f"zeros: L2 {regularization['L2']['zero_coefficients']}, "
          f"L1 {regularization['L1']['zero_coefficients']}; removed {regularization['removed_by_l1']}")
    print(pd.DataFrame(results["importance"]["rows"]).round(4).to_string(index=False))

    # Task 8: fairness check of the champion at the chosen threshold
    results["fairness"] = fairness_by_city_tier(x_test, y_test, champion_test_probabilities,
                                                results["threshold"]["cheapest"])
    print(pd.DataFrame(results["fairness"]["groups"]).T.round(4).to_string())
    print("gaps", {k: round(v, 4) for k, v in results["fairness"]["gaps"].items()})

    # Task 9: versioning. v1 is the best untuned baseline, v2 the champion,
    # both by CV average precision.
    feature_columns = list(inputs.columns)
    results["versions"] = [
        save_version("v1", results["selection"]["best_untuned"],
                     fitted[results["selection"]["best_untuned"]], feature_columns, results),
        save_version("v2", results["selection"]["champion"], champion, feature_columns, results),
    ]
    for entry in results["versions"]:
        print(f"saved {entry['file']}: {entry['model_name']}, test AUC {entry['test_roc_auc']:.4f}")

    TRAIN_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
