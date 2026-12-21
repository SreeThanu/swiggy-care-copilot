"""Part B task 1: customer segments with K-Means.

Run from the repository root (after python -m src.features):
    python -m src.segments
It builds one row per customer, standardises three behaviour columns, runs
K-Means for K = 2 to 6, chooses K, fits the final model and writes:
    data/processed/customer_segments.csv  (customer_id, segment, segment_name)
    data/processed/orders_model.csv       (order features + segment)
    models/segmenter.pkl                  (scaler, K-Means, labels, names)
    models/segment_results.json           (numbers for docs/modelling_report.md)
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    CUSTOMER_SEGMENTS, ORDERS_FEATURES, ORDERS_MODEL, RANDOM_STATE,
    SEGMENTER, SEGMENT_RESULTS, TARGET,
)

SEGMENT_COLUMNS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
K_RANGE = range(2, 7)
N_INIT = 10

# Business names, each given to the segment that is most extreme on one trait:
# (column, "high" or "low", name).
SEGMENT_TRAIT_NAMES = [
    ("orders_last_90d", "high", "Frequent regulars"),
    ("avg_order_value_inr", "high", "Big-basket spenders"),
    ("customer_tenure_days", "low", "New occasional customers"),
]


def customer_table(order_features):
    """One row per customer_id with the three segmentation columns.

    The columns are customer attributes repeated on every order, so the
    first order of each customer carries the customer's values."""
    return (order_features.groupby("customer_id", sort=True)[SEGMENT_COLUMNS]
            .first().reset_index())


def sweep_k(scaled_values, k_values=K_RANGE):
    """Inertia and silhouette score of K-Means for every K."""
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT).fit(scaled_values)
        rows.append({"K": k, "inertia": float(model.inertia_),
                     "silhouette": float(silhouette_score(scaled_values, model.labels_))})
    sweep = pd.DataFrame(rows)
    # Share of the previous K's inertia removed by adding one more cluster.
    sweep["inertia drop %"] = 100 * (1 - sweep["inertia"] / sweep["inertia"].shift(1))
    return sweep


def choose_k(sweep):
    """Pick the K with the highest silhouette score, and check that it is also
    where the elbow is: adding the K-th cluster removes more inertia than
    adding the next one does."""
    best = sweep.loc[sweep["silhouette"].idxmax()]
    k = int(best["K"])
    drops = sweep.set_index("K")["inertia drop %"]
    is_elbow = k + 1 not in drops.index or drops.get(k, np.inf) > drops[k + 1]
    return k, bool(is_elbow)


def name_segments(profile):
    """Give each segment a business name from its profile.

    Each trait in SEGMENT_TRAIT_NAMES is assigned, in order, to the not yet
    named segment that is most extreme on it. Segments left over keep a
    generic name."""
    names = {}
    for column, direction, name in SEGMENT_TRAIT_NAMES:
        candidates = profile.loc[[s for s in profile.index if s not in names], column]
        if candidates.empty:
            break
        chosen = candidates.idxmax() if direction == "high" else candidates.idxmin()
        names[chosen] = name
    for segment in profile.index:
        names.setdefault(segment, f"Segment {segment}")
    return names


def fit_segmenter(customers, k):
    """Fit the scaler and K-Means, and relabel the clusters so that segment 0
    has the most orders in the last 90 days (K-Means numbers clusters
    arbitrarily; a fixed order makes the reports easier to read)."""
    scaler = StandardScaler().fit(customers[SEGMENT_COLUMNS])
    kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=N_INIT)
    raw_labels = kmeans.fit_predict(scaler.transform(customers[SEGMENT_COLUMNS]))
    centre_frequency = scaler.inverse_transform(kmeans.cluster_centers_)[:, 0]
    order = np.argsort(-centre_frequency)
    label_map = {int(raw): new for new, raw in enumerate(order)}
    return {"scaler": scaler, "kmeans": kmeans, "label_map": label_map,
            "columns": SEGMENT_COLUMNS, "k": k}, np.array([label_map[int(r)] for r in raw_labels])


def assign_segments(segmenter, frame):
    """Segment for every row of a frame holding the three segmentation columns.
    Used for customers that are not in customer_segments.csv."""
    scaled = segmenter["scaler"].transform(frame[segmenter["columns"]])
    raw_labels = segmenter["kmeans"].predict(scaled)
    return np.array([segmenter["label_map"][int(r)] for r in raw_labels])


def segment_profile(customers, order_model, names):
    """Per segment: customers, mean of the three columns, order-level refund rate."""
    profile = customers.groupby("segment")[SEGMENT_COLUMNS].mean()
    profile.insert(0, "customers", customers.groupby("segment").size())
    orders_per_segment = order_model.groupby("segment")[TARGET].agg(["count", "sum"])
    profile["orders"] = orders_per_segment["count"]
    profile["refund rate %"] = 100 * orders_per_segment["sum"] / orders_per_segment["count"]
    profile.insert(0, "name", pd.Series(names))
    return profile


def main():
    order_features = pd.read_csv(ORDERS_FEATURES)
    customers = customer_table(order_features)
    assert len(customers) == 1048, f"expected 1,048 customers, got {len(customers)}"

    scaled = StandardScaler().fit_transform(customers[SEGMENT_COLUMNS])
    sweep = sweep_k(scaled)
    k, is_elbow = choose_k(sweep)

    segmenter, labels = fit_segmenter(customers, k)
    customers["segment"] = labels
    names = name_segments(customers.groupby("segment")[SEGMENT_COLUMNS].mean())
    segmenter["names"] = names
    customers["segment_name"] = customers["segment"].map(names)

    order_model = order_features.merge(customers[["customer_id", "segment"]],
                                       on="customer_id", how="left", validate="many_to_one")
    assert len(order_model) == len(order_features) and order_model["segment"].notna().all()

    profile = segment_profile(customers, order_model, names)

    customers[["customer_id", "segment", "segment_name"]].to_csv(CUSTOMER_SEGMENTS, index=False)
    order_model.to_csv(ORDERS_MODEL, index=False)
    SEGMENTER.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(segmenter, SEGMENTER)

    results = {
        "customers": len(customers),
        "columns": SEGMENT_COLUMNS,
        "n_init": N_INIT,
        # K = 2 has no previous K, so its inertia drop is stored as null.
        "sweep": sweep.astype(object).where(sweep.notna(), None).to_dict(orient="records"),
        "chosen_k": k,
        "chosen_k_is_elbow": is_elbow,
        "profile": profile.reset_index().to_dict(orient="records"),
    }
    SEGMENT_RESULTS.write_text(json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8")

    print(sweep.round(4).to_string(index=False))
    print(f"chosen K = {k} (elbow agrees: {is_elbow})")
    print(profile.round(2).to_string())


if __name__ == "__main__":
    main()
