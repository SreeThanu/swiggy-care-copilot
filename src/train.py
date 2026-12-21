"""Part B tasks 2 to 9: train, tune, check and version the refund-risk model.

Run from the repository root (after python -m src.segments):
    python -m src.train
It reads data/processed/orders_model.csv and writes models/train_results.json,
which python -m src.part_b_reports turns into docs/modelling_report.md.
"""
import json

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import ORDERS_MODEL, RANDOM_STATE, SEGMENTER, TARGET, TRAIN_RESULTS

TEST_SIZE = 0.20

# Identifiers, the target and the text label distance_band (its ordinal code
# distance_band_code is kept) never enter the model. segment is replaced by
# its one-hot columns.
NON_FEATURE_COLUMNS = ["order_id", "customer_id", TARGET, "distance_band", "segment"]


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


def main():
    order_model = pd.read_csv(ORDERS_MODEL)
    segmenter = joblib.load(SEGMENTER)
    inputs = model_inputs(order_model, segmenter["k"])
    target = order_model[TARGET].astype(int)
    x_train, x_test, y_train, y_test = split_orders(inputs, target)

    results = {
        "feature_columns": list(inputs.columns),
        "split": {"train": class_counts(y_train), "test": class_counts(y_test),
                  "all": class_counts(target)},
    }
    print(f"{len(inputs.columns)} feature columns")
    print(pd.DataFrame(results["split"]).T.to_string())

    TRAIN_RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
