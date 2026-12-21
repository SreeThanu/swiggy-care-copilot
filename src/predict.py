"""Parts B and F: load the refund-risk model and score orders.

RISK_THRESHOLD is the cheapest threshold in the cost table of
docs/modelling_report.md section 6 (FP INR 15, FN INR 120), chosen on the
test set as the brief allows. The Part B acceptance checks assert that it
equals the cheapest threshold in models/train_results.json.

predict_one (one order, immediate result) and predict_batch (a whole file)
both go through score_orders, so they build features, look up segments and
order the model's columns in exactly the same way.

Run from the repository root to score every cleaned order:
    python -m src.predict
"""
from functools import lru_cache

import joblib
import pandas as pd

from src.config import CUSTOMER_SEGMENTS, MODEL_FILES, ORDERS_CLEAN, PROCESSED_DIR, SEGMENTER, TARGET
from src.features import build_features
from src.segments import assign_segments
from src.train import model_inputs

RISK_THRESHOLD = 0.2
DEFAULT_VERSION = "v2"
BATCH_OUTPUT = PROCESSED_DIR / "orders_risk_scores.csv"


@lru_cache(maxsize=None)
def load_model(version=DEFAULT_VERSION):
    """Load a saved model bundle ("v1" or "v2").

    The bundle is a dict with the fitted model under "model", the training
    feature columns in order under "feature_columns", and registry metadata."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; choose from {sorted(MODEL_FILES)}")
    return joblib.load(MODEL_FILES[version])


@lru_cache(maxsize=None)
def load_segment_lookup():
    """customer_id -> segment from data/processed/customer_segments.csv."""
    mapping = pd.read_csv(CUSTOMER_SEGMENTS)
    return dict(zip(mapping["customer_id"], mapping["segment"]))


@lru_cache(maxsize=None)
def load_segmenter():
    """The fitted scaler and K-Means model, for customers not in the lookup."""
    return joblib.load(SEGMENTER)


def segments_for(orders):
    """Segment of each order's customer: looked up by customer_id, or, for a
    customer not seen in training, assigned by the saved K-Means model from
    the order's own customer columns."""
    lookup = load_segment_lookup()
    segments = orders["customer_id"].map(lookup)
    unknown = segments.isna()
    if unknown.any():
        segments[unknown] = assign_segments(load_segmenter(), orders.loc[unknown])
    return segments.astype(int)


def score_orders(orders, version=DEFAULT_VERSION):
    """Refund probability for every row of a cleaned-orders DataFrame.

    Builds features with the Part A function, attaches the segment, and
    reindexes to the exact columns the model was trained on."""
    bundle = load_model(version)
    orders = orders.drop(columns=[TARGET], errors="ignore").reset_index(drop=True)
    features = build_features(orders)
    features["segment"] = segments_for(orders)
    inputs = model_inputs(features, load_segmenter()["k"])
    inputs = inputs.reindex(columns=bundle["feature_columns"], fill_value=0.0)
    return bundle["model"].predict_proba(inputs)[:, 1]


def predict_one(order_dict, version=DEFAULT_VERSION):
    """Refund-risk probability of one cleaned order, given as a dict of its
    columns (everything except refund_requested; order_date may be ISO text)."""
    return float(score_orders(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv, output_csv, version=DEFAULT_VERSION):
    """Score every order in a cleaned-orders CSV.

    Writes order_id, refund_probability and is_risky (probability at or above
    RISK_THRESHOLD) to output_csv and returns the same DataFrame."""
    orders = pd.read_csv(input_csv)
    probabilities = score_orders(orders, version)
    scored = pd.DataFrame({
        "order_id": orders["order_id"],
        "refund_probability": probabilities,
        "is_risky": probabilities >= RISK_THRESHOLD,
    })
    scored.to_csv(output_csv, index=False)
    return scored


def main():
    scored = predict_batch(ORDERS_CLEAN, BATCH_OUTPUT)
    print(f"scored {len(scored):,} orders; {int(scored['is_risky'].sum()):,} at or above "
          f"RISK_THRESHOLD {RISK_THRESHOLD}; wrote {BATCH_OUTPUT.name}")


if __name__ == "__main__":
    main()
