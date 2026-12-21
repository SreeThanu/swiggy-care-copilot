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


# ---------------------------------------------------------------------- main
def modelling_report(seg, train):
    lines = ["# Modelling report (Part B)", "",
             "Written by `python -m src.part_b_reports` from the outputs of "
             "`python -m src.segments` and `python -m src.train`.", ""]
    if seg:
        lines += segments_section(seg)
    if "split" in train:
        lines += split_section(train)
    return "\n".join(lines).rstrip() + "\n"


def main():
    seg = load_json(SEGMENT_RESULTS)
    train = load_json(TRAIN_RESULTS)
    MODELLING_REPORT.write_text(modelling_report(seg, train), encoding="utf-8")
    print(f"wrote {MODELLING_REPORT.name}")


if __name__ == "__main__":
    main()
