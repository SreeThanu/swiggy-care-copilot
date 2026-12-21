"""Part A: loading, auditing, exploring and cleaning the order data.

Run from the repository root:
    python -m src.data
It reads data/raw/orders.csv, cleans it, checks the result and writes
data/processed/orders_clean.csv. The reports are written by
python -m src.part_a_reports.
"""
import pandas as pd

from src.config import ORDERS_CLEAN, ORDERS_RAW, TARGET, TICKETS_RAW

# order_date in the raw file is text in DD-MM-YYYY form.
RAW_DATE_FORMAT = "%d-%m-%Y"

# Columns with missing values and the statistic used to fill them.
# The reasons are written in docs/data_audit.md.
FILL_STATISTICS = {
    "restaurant_rating": "median",
    "customer_age": "median",
}

# The four columns the EDA summarises.
EDA_COLUMNS = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating",
]


# ------------------------------------------------------------------ loading
def read_orders(path=ORDERS_RAW):
    """Read the orders file and return it as a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path=TICKETS_RAW):
    """Read the care-tickets file and return it as a DataFrame."""
    return pd.read_csv(path)


# -------------------------------------------------------------------- audit
def audit_orders(df):
    """Return the raw-data audit as a dictionary.

    Keys: shape, dtypes (one per column), missing (count per column),
    duplicate_rows (fully duplicated rows) and describe (numeric columns).
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.select_dtypes(include="number").describe(),
    }


def iqr_fences(values, multiplier=1.5):
    """Return Q1, Q3, IQR and the lower and upper fences of a numeric Series."""
    first_quartile, third_quartile = values.quantile([0.25, 0.75])
    spread = third_quartile - first_quartile
    return {
        "q1": first_quartile,
        "q3": third_quartile,
        "iqr": spread,
        "lower": first_quartile - multiplier * spread,
        "upper": third_quartile + multiplier * spread,
    }


# ---------------------------------------------------------------------- EDA
def five_number_summary(df, columns=EDA_COLUMNS):
    """Minimum, Q1, median, Q3, maximum and skewness for each column."""
    rows = {}
    for column in columns:
        values = df[column].dropna()
        rows[column] = {
            "min": values.min(),
            "Q1": values.quantile(0.25),
            "median": values.median(),
            "Q3": values.quantile(0.75),
            "max": values.max(),
            "skewness": values.skew(),
        }
    return pd.DataFrame(rows).T


def iqr_outlier_counts(df, columns=EDA_COLUMNS):
    """Count values outside Q1 - 1.5*IQR and Q3 + 1.5*IQR for each column."""
    rows = {}
    for column in columns:
        values = df[column].dropna()
        fences = iqr_fences(values)
        below = int((values < fences["lower"]).sum())
        above = int((values > fences["upper"]).sum())
        rows[column] = {
            "Q1": fences["q1"],
            "Q3": fences["q3"],
            "IQR": fences["iqr"],
            "lower fence": fences["lower"],
            "upper fence": fences["upper"],
            "below lower": below,
            "above upper": above,
            "total outliers": below + above,
        }
    return pd.DataFrame(rows).T


def correlations_with_target(df, target=TARGET):
    """Pearson correlation of every numeric column with the target,
    sorted by absolute value (largest first)."""
    numeric = df.select_dtypes(include="number")
    correlations = numeric.drop(columns=[target]).corrwith(numeric[target])
    return correlations.reindex(correlations.abs().sort_values(ascending=False).index)


def refund_rate_by(df, column, target=TARGET):
    """Orders, refunds and refund rate (percent) for each value of a column."""
    grouped = df.groupby(column)[target].agg(orders="count", refunds="sum")
    grouped["refund rate %"] = 100 * grouped["refunds"] / grouped["orders"]
    return grouped.sort_values("refund rate %", ascending=False)


# ----------------------------------------------------------------- cleaning
def fill_values(df):
    """The value used to fill each column in FILL_STATISTICS.

    Computed on the de-duplicated orders (all 4,000 rows, by design)."""
    return {column: float(df[column].agg(statistic))
            for column, statistic in FILL_STATISTICS.items()}


def clean_orders(df):
    """Return a cleaned copy of the raw orders.

    1. Drops exact duplicate rows, keeping the first occurrence.
    2. Converts order_date from DD-MM-YYYY text to a datetime.
    3. Fills missing restaurant_rating and customer_age with their medians.
    4. Adds is_high_value_order, which flags order_value_inr outliers by the
       1.5 x IQR rule instead of deleting them.
    """
    cleaned = df.drop_duplicates(keep="first").reset_index(drop=True)
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format=RAW_DATE_FORMAT)
    for column, value in fill_values(cleaned).items():
        cleaned[column] = cleaned[column].fillna(value)
    fences = iqr_fences(cleaned["order_value_inr"])
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < fences["lower"])
        | (cleaned["order_value_inr"] > fences["upper"])
    )
    return cleaned


def check_clean_orders(cleaned):
    """Raise an AssertionError if the cleaned table breaks the Part A contract."""
    assert len(cleaned) == 4000, f"expected 4,000 rows, got {len(cleaned)}"
    assert int(cleaned.isna().sum().sum()) == 0, "cleaned orders still have missing values"
    assert cleaned["order_id"].is_unique, "order_id is not unique"


def main():
    raw_orders = read_orders()
    cleaned = clean_orders(raw_orders)
    check_clean_orders(cleaned)
    ORDERS_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(ORDERS_CLEAN, index=False)
    print(f"raw {raw_orders.shape} -> clean {cleaned.shape}; "
          f"flagged high-value orders: {int(cleaned['is_high_value_order'].sum())}")
    print(f"wrote {ORDERS_CLEAN.relative_to(ORDERS_CLEAN.parents[2])}")


if __name__ == "__main__":
    main()
