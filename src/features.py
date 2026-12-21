"""Part A: feature engineering on the cleaned orders.

Run from the repository root (after python -m src.data):
    python -m src.features
It reads data/processed/orders_clean.csv and writes
data/processed/orders_features.csv.

build_features works on any number of rows, including a single order, because
every one-hot column comes from a fixed list of known values instead of from
whatever values happen to appear in the input. Parts B, E and F rely on that.
"""
import re

import numpy as np
import pandas as pd

from src.config import ORDERS_CLEAN, ORDERS_FEATURES, TARGET

# Manually chosen distance bands. The open top band means every distance,
# including the generator's 14 km cap, lands in a band.
DISTANCE_BAND_EDGES = [0, 2, 4, 6, 9, np.inf]
DISTANCE_BAND_LABELS = ["0-2 km", "2-4 km", "4-6 km", "6-9 km", "9+ km"]

# Explicit ordinal mapping that keeps Basic < Silver < Gold.
MEMBERSHIP_LEVEL_CODES = {"Basic": 0, "Silver": 1, "Gold": 2}

# Every value each nominal column can take in this dataset.
ONE_HOT_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani",
                         "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}

ID_COLUMNS = ["order_id", "customer_id"]

# Numeric columns of the cleaned orders carried over unchanged.
PASSTHROUGH_COLUMNS = [
    "order_hour", "items_count", "order_value_inr", "delivery_distance_km",
    "promised_eta_min", "actual_delivery_min", "restaurant_rating",
    "customer_age", "customer_tenure_days", "orders_last_90d",
    "avg_order_value_inr",
]


def one_hot_column_name(column, level):
    """Column name for one level, e.g. payment_mode_cash_on_delivery."""
    return f"{column}_{re.sub(r'[^a-z0-9]+', '_', level.lower()).strip('_')}"


ONE_HOT_COLUMNS = [one_hot_column_name(column, level)
                   for column, levels in ONE_HOT_LEVELS.items() for level in levels]


def as_datetime(values):
    """Return order dates as datetimes, whether they arrive as datetimes
    (straight from clean_orders) or as ISO text (read back from CSV or JSON)."""
    if pd.api.types.is_datetime64_any_dtype(values):
        return values
    return pd.to_datetime(values, format="ISO8601")


def build_features(df):
    """Return a new feature DataFrame built from cleaned orders.

    Contains: the ID columns; the numeric columns unchanged; the
    is_high_value_order flag; order_month, order_dayofweek, is_weekend;
    delay_min, delay_ratio, value_per_item; distance_band and its ordinal
    code; membership_level_code; one-hot columns for city_tier,
    cuisine_category, payment_mode and weather; and refund_requested when the
    input has it. No scaling is done here: Part B scales inside a pipeline
    fitted on the training split only.
    """
    orders = df.reset_index(drop=True)
    features = orders[ID_COLUMNS + PASSTHROUGH_COLUMNS].copy()
    features["is_high_value_order"] = orders["is_high_value_order"].astype(int)

    order_dates = as_datetime(orders["order_date"])
    features["order_month"] = order_dates.dt.month
    features["order_dayofweek"] = order_dates.dt.day_of_week        # Monday = 0
    features["is_weekend"] = (features["order_dayofweek"] >= 5).astype(int)

    features["delay_min"] = orders["actual_delivery_min"] - orders["promised_eta_min"]
    features["delay_ratio"] = features["delay_min"] / orders["promised_eta_min"]
    features["value_per_item"] = orders["order_value_inr"] / orders["items_count"]

    bands = pd.cut(orders["delivery_distance_km"], bins=DISTANCE_BAND_EDGES,
                   labels=DISTANCE_BAND_LABELS, include_lowest=True, right=True)
    features["distance_band"] = bands
    features["distance_band_code"] = bands.cat.codes

    features["membership_level_code"] = orders["membership_level"].map(MEMBERSHIP_LEVEL_CODES)

    for column, levels in ONE_HOT_LEVELS.items():
        for level in levels:
            features[one_hot_column_name(column, level)] = (orders[column] == level).astype(int)

    if TARGET in orders.columns:
        features[TARGET] = orders[TARGET]
    return features


REQUIRED_COLUMNS = ID_COLUMNS + [
    "order_month", "order_dayofweek", "is_weekend",
    "delay_min", "delay_ratio", "value_per_item",
    "distance_band", "membership_level_code",
] + ONE_HOT_COLUMNS + [TARGET]


def check_features(features, cleaned):
    """Raise an AssertionError if the feature table breaks the Part A contract."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in features.columns]
    assert not missing_columns, f"missing feature columns: {missing_columns}"
    assert len(features) == len(cleaned), "row count changed during feature building"
    assert int(features["distance_band"].isna().sum()) == 0, "some rows have no distance band"
    codes_by_level = features.groupby(cleaned["membership_level"])["membership_level_code"].first()
    assert codes_by_level["Basic"] < codes_by_level["Silver"] < codes_by_level["Gold"], \
        "membership order broken"


def main():
    cleaned = pd.read_csv(ORDERS_CLEAN)
    features = build_features(cleaned)
    check_features(features, cleaned)
    features.to_csv(ORDERS_FEATURES, index=False)
    print(f"features {features.shape}; distance bands: "
          f"{features['distance_band'].value_counts(sort=False).to_dict()}")
    print(f"wrote {ORDERS_FEATURES.relative_to(ORDERS_FEATURES.parents[2])}")


if __name__ == "__main__":
    main()
