"""Part B acceptance checks: every criterion in the brief as an assertion.

Run from the repository root (after the Part B commands in README):
    python -m src.check_part_b
Prints PASS or FAIL for each check and exits with status 1 if any fail.
"""
import ast
import inspect
import re
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import part_b_reports, train
from src.config import (
    CUSTOMER_SEGMENTS, MODEL_FILES, MODEL_REGISTRY, MODELLING_REPORT, ORDERS_CLEAN, ORDERS_MODEL,
    PROJECT_ROOT, SEGMENTER, SEGMENT_RESULTS, TARGET, TRAIN_RESULTS,
)
from src.predict import RISK_THRESHOLD, load_model, predict_batch, predict_one

REPORT_SECTIONS = [
    "## 1. Customer segments", "### Segment profile", "## 2. Train/test split",
    "## 3. Baselines and the right metric", "## 4. Ensembles and cross-validation",
    "## 5. Tuning", "### Champion", "### Confusion counts and metrics of every model",
    "## 6. Decision threshold with a cost", "## 7. Regularization and interpretation",
    "### L1 versus L2 logistic regression", "### Random forest importance",
    "## 8. Fairness check (city tier)", "## 9. Versioning",
]


def load_state():
    seg = part_b_reports.load_json(SEGMENT_RESULTS)
    results = part_b_reports.load_json(TRAIN_RESULTS)
    order_model = pd.read_csv(ORDERS_MODEL)
    inputs = train.model_inputs(order_model, joblib.load(SEGMENTER)["k"])
    x_train, x_test, y_train, y_test = train.split_orders(inputs, order_model[TARGET].astype(int))
    return {"seg": seg, "results": results, "report": MODELLING_REPORT.read_text(encoding="utf-8"),
            "registry": MODEL_REGISTRY.read_text(encoding="utf-8"),
            "x_train": x_train, "x_test": x_test, "y_train": y_train, "y_test": y_test}


# --------------------------------------------------------------- the checks
def check_report_sections(s):
    missing = [heading for heading in REPORT_SECTIONS if heading not in s["report"]]
    assert not missing, f"missing sections: {missing}"


def check_report_written_by_code(s):
    expected = part_b_reports.modelling_report(s["seg"], s["results"])
    assert s["report"] == expected, "modelling_report.md differs from what the code writes"
    assert s["registry"] == part_b_reports.model_registry(s["results"]), \
        "model_registry.md differs from what the code writes"


def check_k_sweep(s):
    sweep = pd.DataFrame(s["seg"]["sweep"])
    assert list(sweep["K"]) == [2, 3, 4, 5, 6]
    assert sweep["inertia"].notna().all() and sweep["silhouette"].notna().all()
    for k in range(2, 7):
        assert f"| {k} | " in s["report"], f"K={k} row missing from report"


def check_segments_files(s):
    mapping = pd.read_csv(CUSTOMER_SEGMENTS)
    assert len(mapping) == 1048 and mapping["customer_id"].is_unique
    assert {"customer_id", "segment"} <= set(mapping.columns)
    order_model = pd.read_csv(ORDERS_MODEL)
    assert len(order_model) == 4000 and order_model["segment"].notna().all()
    segmenter = joblib.load(SEGMENTER)
    assert isinstance(segmenter["scaler"], StandardScaler) and hasattr(segmenter["kmeans"], "cluster_centers_")
    profile = pd.DataFrame(s["seg"]["profile"])
    assert profile["name"].str.len().gt(0).all() and profile["customers"].sum() == 1048


def check_split(s):
    split = s["results"]["split"]
    assert split["train"]["total"] == 3200 and split["test"]["total"] == 800
    assert split["all"]["refund (1)"] == 427
    for part in ["train", "test"]:
        assert abs(split[part]["refund rate %"] - 10.675) < 0.1, f"{part} not stratified"


def check_baseline_metric(s):
    accuracy = s["results"]["baseline"]["always_no_refund_accuracy"]
    assert abs(accuracy - (s["y_test"] == 0).mean()) < 1e-12
    assert f"{accuracy:.4f}" in s["report"]


def check_scaler_fitted_on_train_only(s):
    v1 = load_model("v1")["model"]
    for model in [v1, train.logistic_regression_pipeline(), train.regularized_logistic(1.0)]:
        assert isinstance(model, Pipeline) and isinstance(model[0], StandardScaler)
    fitted_on = v1[0].mean_
    assert np.allclose(fitted_on, s["x_train"].mean().to_numpy()), "v1 scaler not fitted on train part"
    full_mean = pd.concat([s["x_train"], s["x_test"]]).mean().to_numpy()
    assert not np.allclose(fitted_on, full_mean), "v1 scaler looks fitted on train + test"


def check_stratified_five_fold_cv(s):
    folds = train.cv_folds()
    assert isinstance(folds, StratifiedKFold) and folds.n_splits == 5
    for name, summary in s["results"]["untuned"].items():
        assert "cv_roc_auc_mean" in summary and "cv_roc_auc_std" in summary, name


def check_random_forest_oob(s):
    assert train.random_forest().get_params()["oob_score"] is True
    assert 0 < s["results"]["untuned"]["random forest"]["oob_score"] <= 1


def check_tuning_setup(s):
    tuning = s["results"]["tuning"]
    grid = tuning["forest_grid"]
    assert sum(len(values) >= 3 for values in grid.values()) >= 2, "grid needs 2 params x 3 values"
    assert tuning["tuned random forest"]["combinations_evaluated"] == int(np.prod([len(v) for v in grid.values()]))
    assert tuning["tuned XGBoost"]["combinations_evaluated"] == tuning["xgboost_n_iter"]
    assert tuning["scoring"] in s["report"]


def check_choices_by_cv_not_test(s):
    selection = s["results"]["selection"]
    scores = selection["cv_scores"]
    assert selection["champion"] == max(scores, key=scores.get)
    untuned = {name: scores[name] for name in s["results"]["untuned"]}
    assert selection["best_untuned"] == max(untuned, key=untuned.get)
    assert "picked by its cross-validated score, not by test score" in s["report"]


def check_threshold(s):
    threshold = s["results"]["threshold"]
    for row in threshold["rows"]:
        assert row["cost_inr"] == 15 * row["fp"] + 120 * row["fn"]
    cheapest = min(threshold["rows"], key=lambda r: (r["cost_inr"], r["threshold"]))["threshold"]
    assert [r["threshold"] for r in threshold["rows"]] == [0.2, 0.3, 0.4, 0.5]
    assert RISK_THRESHOLD == cheapest == threshold["cheapest"], "RISK_THRESHOLD is not the cheapest"
    assert "**Limitation:** this threshold was chosen on the test set" in s["report"]


def check_regularization(s):
    reg = s["results"]["regularization"]
    assert reg["solver"] in {"saga", "liblinear"}
    assert reg["L2"]["zero_coefficients"] == 0 and reg["L1"]["zero_coefficients"] > 0
    assert len(reg["removed_by_l1"]) == reg["L1"]["zero_coefficients"]
    assert f"solver **`{reg['solver']}`**" in s["report"]


def check_importances(s):
    rows = s["results"]["importance"]["rows"]
    assert len(rows) == 10
    source = inspect.getsource(train.feature_importances)
    assert 'scoring="roc_auc"' in source, "permutation importance must use roc_auc"
    assert "No real signal" in s["report"] and "make business sense" in s["report"]


def check_fairness(s):
    fair = s["results"]["fairness"]
    groups = fair["groups"]
    assert set(groups) == {"Metro", "Tier-2"} and fair["threshold"] == RISK_THRESHOLD
    assert groups["Metro"]["orders"] + groups["Tier-2"]["orders"] == 800
    assert groups["Metro"]["positives"] + groups["Tier-2"]["positives"] == 85
    tier2 = s["x_test"]["city_tier_metro"] == 0
    assert groups["Tier-2"]["positives"] == int(s["y_test"][tier2].sum())
    for key, gap in fair["gaps"].items():
        assert abs(gap - abs(groups["Metro"][key] - groups["Tier-2"][key])) < 1e-12
    assert "indicative only" in s["report"] and "Mitigation" in s["report"]


def check_two_models_load(s):
    v1, v2 = load_model("v1"), load_model("v2")
    assert MODEL_FILES["v1"].exists() and MODEL_FILES["v2"].exists()
    assert v1["model_name"] == s["results"]["selection"]["best_untuned"]
    assert v2["model_name"] == s["results"]["selection"]["champion"]
    assert v1["feature_columns"] == v2["feature_columns"] == list(s["x_test"].columns)


def check_registry(s):
    registry = s["registry"]
    for entry in s["results"]["versions"]:
        assert f"| {entry['version']} | `{entry['file']}`" in registry
        for value in [entry["test_roc_auc"], entry["test_f1_at_0_5"]]:
            assert f"{value:.4f}" in registry and f"{value:.4f}" in s["report"]
        assert re.search(r"\d{4}-\d{2}-\d{2}", registry)


def check_predict_one_matches_batch(s):
    orders = pd.read_csv(ORDERS_CLEAN)
    with tempfile.TemporaryDirectory() as folder:
        batch = predict_batch(ORDERS_CLEAN, Path(folder) / "scores.csv")
    sample = orders.drop(columns=[TARGET]).sample(20, random_state=42)
    singles = np.array([predict_one(row.to_dict()) for _, row in sample.iterrows()])
    difference = np.abs(singles - batch.loc[sample.index, "refund_probability"].to_numpy()).max()
    assert difference <= 1e-9, f"max difference {difference}"


def check_requirements_pinned(s):
    pinned = {}
    for line in (PROJECT_ROOT / "requirements.txt").read_text().splitlines():
        if line.strip():
            name, _, version = line.partition("==")
            assert version, f"not pinned: {line}"
            pinned[name.lower()] = version
    # Import name -> pip package name where they differ.
    import_names = {"sklearn": "scikit-learn", "sentence_transformers": "sentence-transformers"}
    standard = set(sys.stdlib_module_names) | {"src", "app"}  # local packages
    for path in sorted((PROJECT_ROOT / "src").glob("*.py")) + [PROJECT_ROOT / "app.py"]:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for name in names:
                top = name.split(".")[0]
                if top not in standard:
                    assert import_names.get(top, top).lower() in pinned, f"{path.name} imports unpinned {top}"


def check_readme_commands(s):
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    commands = ["python -m src.features", "python -m src.segments", "python -m src.train",
                "python -m src.part_b_reports"]
    positions = [readme.find(command) for command in commands]
    assert all(p >= 0 for p in positions) and positions == sorted(positions), "README order wrong"


CHECKS = [
    ("report has every required section", check_report_sections),
    ("report and registry are exactly what the code writes", check_report_written_by_code),
    ("inertia/silhouette table for K = 2 to 6", check_k_sweep),
    ("segments: 1,048 customers, mapping, orders_model, segmenter.pkl, names", check_segments_files),
    ("stratified 80/20 split counts", check_split),
    ("always-no-refund accuracy reported", check_baseline_metric),
    ("modelling scaler fitted on training part only (Pipeline)", check_scaler_fitted_on_train_only),
    ("5-fold stratified CV for all three models", check_stratified_five_fold_cv),
    ("random forest uses oob_score=True", check_random_forest_oob),
    ("grid >= 2 params x 3 values; randomized search fixed n_iter", check_tuning_setup),
    ("champion and v1 chosen by CV score, not test", check_choices_by_cv_not_test),
    ("RISK_THRESHOLD equals cheapest; costs correct; limitation stated", check_threshold),
    ("L1/L2 comparison with L1-capable solver", check_regularization),
    ("impurity + permutation (roc_auc) importance tables", check_importances),
    ("fairness table: Metro vs Tier-2 at RISK_THRESHOLD", check_fairness),
    ("model_v1.pkl and model_v2.pkl load via load_model", check_two_models_load),
    ("registry lists both versions with real metrics", check_registry),
    ("predict_one and predict_batch agree within 1e-9 on 20 orders", check_predict_one_matches_batch),
    ("every third-party import pinned in requirements.txt", check_requirements_pinned),
    ("README reproduce commands in run order", check_readme_commands),
]


def main():
    state = load_state()
    failures = 0
    for number, (label, check) in enumerate(CHECKS, start=1):
        try:
            check(state)
            print(f"PASS {number:2d}. {label}")
        except AssertionError as error:
            failures += 1
            print(f"FAIL {number:2d}. {label}: {error}")
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} Part B checks passed")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
