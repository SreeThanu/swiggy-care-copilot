"""Part B tasks 2 to 9: train, tune, check and version the refund-risk model.

Run from the repository root (after python -m src.segments):
    python -m src.train
It reads data/processed/orders_model.csv and writes models/train_results.json,
which python -m src.part_b_reports turns into docs/modelling_report.md.
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import ORDERS_MODEL, RANDOM_STATE, SEGMENTER, TARGET, TRAIN_RESULTS

TEST_SIZE = 0.20
DEFAULT_THRESHOLD = 0.5
CV_FOLDS = 5
# A training score more than this far above the cross-validated score is
# called overfitting in the report.
OVERFIT_GAP = 0.05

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

    TRAIN_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
