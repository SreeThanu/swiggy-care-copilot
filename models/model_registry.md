# Model registry (Part B)

Written by `python -m src.part_b_reports` from `models/train_results.json`. One row per saved model version; metrics are on the 20% stratified test set (F1 at threshold 0.5), and the CV score is 5-fold stratified average precision on the training part. The deployed decision threshold is RISK_THRESHOLD = 0.2 (`src/predict.py`).

| version | file name | training data file | model | model type | key hyperparameters | test ROC AUC | test F1 (threshold 0.5) | CV average precision | date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | logistic regression | Pipeline(StandardScaler, LogisticRegression) | `alpha=1.0`, `l1_ratio=0.0`, `solver=auto`, `max_iter=2000`, `scaling=StandardScaler in pipeline` | 0.7892 | 0.3429 | 0.4113 | 2026-12-21 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | tuned XGBoost | XGBClassifier | `colsample_bytree=0.6`, `learning_rate=0.03`, `max_depth=2`, `min_child_weight=3`, `n_estimators=200`, `reg_lambda=5`, `subsample=0.8` | 0.7976 | 0.3462 | 0.4135 | 2026-12-21 |
