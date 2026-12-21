# Modelling report (Part B)

Written by `python -m src.part_b_reports` from the outputs of `python -m src.segments` and `python -m src.train`.

## 1. Customer segments

One row per customer (1,048 customers) with `orders_last_90d`, `avg_order_value_inr`, `customer_tenure_days`, standardised with `StandardScaler`. K-Means was run for K = 2 to 6 (`random_state=42`, `n_init=10`).

| K | inertia | silhouette | inertia drop % |
| --- | --- | --- | --- |
| 2 | 1,473.6338 | 0.5337 |  |
| 3 | 465.9061 | 0.7000 | 68.3839 |
| 4 | 362.4480 | 0.5825 | 22.2058 |
| 5 | 305.2331 | 0.5777 | 15.7857 |
| 6 | 260.3505 | 0.4919 | 14.7044 |

**Chosen K = 3.** Inertia always falls as K grows, but going from K=2 to K=3 removes 68.4% of it while going from K=3 to K=4 removes only 22.2%, so K=3 is the elbow. K=3 also has the highest silhouette score (0.7000, against 0.5825 for the next best, K=4), so its clusters are both compact and well separated. Both measures point to the same K, and the profile below shows one distinct customer behaviour per segment.

### Segment profile

Means are per customer; the refund rate is over that segment's orders.

| segment | name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | orders | refund rate % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Frequent regulars | 412 | 14.00 | 278.58 | 704.57 | 2,605 | 9.90 |
| 1 | Big-basket spenders | 270 | 5.12 | 740.00 | 510.99 | 720 | 12.78 |
| 2 | New occasional customers | 366 | 2.22 | 325.95 | 60.99 | 675 | 11.41 |

Names come from the profile: each segment is named after the column on which it is most extreme (most orders in 90 days; highest average order value; shortest tenure). The mapping is saved in `data/processed/customer_segments.csv` and the fitted scaler and K-Means model in `models/segmenter.pkl`.

## 2. Train/test split

`data/processed/orders_model.csv` split 80/20 with `random_state=42`, stratified on `refund_requested`, so the refund rate is the same in both parts.

| part | no refund (0) | refund (1) | total | refund rate % |
| --- | --- | --- | --- | --- |
| train | 2,858 | 342 | 3,200 | 10.688 |
| test | 715 | 85 | 800 | 10.625 |
| all | 3,573 | 427 | 4,000 | 10.675 |

The model uses 37 input columns: every column of the feature table except `order_id`, `customer_id`, `refund_requested` and the text label `distance_band` (its ordinal `distance_band_code` is used instead), with `segment` one-hot encoded as `segment_0`, `segment_1`, `segment_2`.

## 3. Baselines and the right metric

A model that always predicts "no refund" scores an accuracy of **0.8938** on the test set (715 of 800 orders), while catching none of the 85 refunds.

Accuracy is a poor measure here because 89.4% of test orders are never refunded, so a model that flags nothing already looks highly accurate. What matters to care managers is how many refund orders are found (recall) and how many flags are correct (precision), which accuracy hides; ROC AUC and F1 measure those.

### Logistic regression (standardised features, threshold 0.5)

`Pipeline(StandardScaler, LogisticRegression)`: the scaler is fitted on the training part only, because it is fitted inside the pipeline.

| test set | predicted no refund (0) | predicted refund (1) |
| --- | --- | --- |
| actual no refund (0) | 713 | 2 |
| actual refund (1) | 67 | 18 |

| model | precision | recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- |
| logistic regression | 0.9000 | 0.2118 | 0.3429 | 0.7892 |

At the default 0.5 threshold the model finds only 18 of 85 refunds (recall 0.2118), and its accuracy of 0.9137 is barely above the always-no-refund baseline; the decision threshold is revisited in section 6.

## 4. Ensembles and cross-validation

Random forest (300 trees, `oob_score=True`) and XGBoost (300 trees, default depth and learning rate), both untuned, next to the logistic regression. Test metrics use threshold 0.5; the CV columns are 5-fold stratified cross-validation on the training part only (`StratifiedKFold(5, shuffle=True, random_state=42)`).

| model | precision | recall | F1 | ROC AUC | CV ROC AUC mean | CV ROC AUC std |
| --- | --- | --- | --- | --- | --- | --- |
| logistic regression | 0.9000 | 0.2118 | 0.3429 | 0.7892 | 0.7635 | 0.0264 |
| random forest | 0.9444 | 0.2000 | 0.3301 | 0.7483 | 0.7414 | 0.0234 |
| XGBoost | 0.6429 | 0.2118 | 0.3186 | 0.6918 | 0.7066 | 0.0313 |

Overfitting check (training ROC AUC on the whole training part minus CV ROC AUC; a gap above 0.05 is called overfitting):

- **logistic regression**: training ROC AUC 0.7877 against CV 0.7635, which does not suggest overfitting: the gap is +0.0241, within 0.05.
- **random forest**: training ROC AUC 1.0000 against CV 0.7414, which suggests overfitting: the training score is 0.2586 above the CV score.
- **XGBoost**: training ROC AUC 1.0000 against CV 0.7066, which suggests overfitting: the training score is 0.2934 above the CV score.

The random forest's out-of-bag score (accuracy on the trees' unseen rows) is 0.9050.

## 5. Tuning

**Scoring metric: `average_precision`** (average precision, the area under the precision-recall curve). With only about one refund in ten orders, ROC AUC is flattered by the many easy no-refund orders; average precision rewards ranking the refund orders at the top of the list, which is what a care team working down a risk-ordered list needs, and it does not depend on any one threshold.

Both searches use the same 5-fold stratified CV on the training part.

Random forest grid (3 x 3 x 2 = 18 combinations, 300 trees, `oob_score=True`):

- `max_depth`: 4, 8, None
- `min_samples_leaf`: 1, 5, 20
- `max_features`: sqrt, 0.5

XGBoost search space (10,800 possible combinations, of which the randomized search samples 30 with `random_state=42`):

- `n_estimators`: 100, 200, 300, 500
- `max_depth`: 2, 3, 4, 5, 6
- `learning_rate`: 0.01, 0.03, 0.05, 0.1, 0.2
- `subsample`: 0.6, 0.8, 1.0
- `colsample_bytree`: 0.6, 0.8, 1.0
- `min_child_weight`: 1, 3, 5, 10
- `reg_lambda`: 1, 5, 10

| model | search | combinations evaluated | model fits (x5 folds) | CV average precision | CV std |
| --- | --- | --- | --- | --- | --- |
| tuned random forest | GridSearchCV | 18 | 90 | 0.4055 | 0.0476 |
| tuned XGBoost | RandomizedSearchCV (n_iter=30) | 30 | 150 | 0.4135 | 0.0547 |

The grid evaluates every one of its 18 combinations; the randomized search evaluates 30 of 10,800.

- Best random forest: `max_depth=4`, `max_features=0.5`, `min_samples_leaf=20`
- Best XGBoost: `colsample_bytree=0.6`, `learning_rate=0.03`, `max_depth=2`, `min_child_weight=3`, `n_estimators=200`, `reg_lambda=5`, `subsample=0.8`

Test-set metrics of each `best_estimator_` (threshold 0.5):

| model | precision | recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- |
| tuned random forest | 1 | 0.1765 | 0.3000 | 0.7880 |
| tuned XGBoost | 0.9474 | 0.2118 | 0.3462 | 0.7976 |

### Champion

All five candidates ranked by CV average precision on the same training folds:

| model | CV average precision |
| --- | --- |
| tuned XGBoost | 0.4135 |
| logistic regression | 0.4113 |
| tuned random forest | 0.4055 |
| random forest | 0.3795 |
| XGBoost | 0.3285 |

**The champion is the tuned XGBoost, picked by its cross-validated score, not by test score.** Its lead over the logistic regression is 0.0023, smaller than its own fold standard deviation (0.0547), so the two are close; the rule fixed in advance (highest CV score wins) still decides. The best untuned baseline by the same rule is the logistic regression.

### Confusion counts and metrics of every model (test set, threshold 0.5)

| model | TP | FP | FN | TN | precision | recall | F1 | ROC AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic regression | 18 | 2 | 67 | 713 | 0.9000 | 0.2118 | 0.3429 | 0.7892 |
| random forest | 17 | 1 | 68 | 714 | 0.9444 | 0.2000 | 0.3301 | 0.7483 |
| XGBoost | 18 | 10 | 67 | 705 | 0.6429 | 0.2118 | 0.3186 | 0.6918 |
| tuned random forest | 15 | 0 | 70 | 715 | 1 | 0.1765 | 0.3000 | 0.7880 |
| tuned XGBoost | 18 | 1 | 67 | 714 | 0.9474 | 0.2118 | 0.3462 | 0.7976 |

## 6. Decision threshold with a cost

Champion: tuned XGBoost. Each false positive costs INR 15 (a proactive check on an order that would not have been refunded) and each false negative costs INR 120 (a refund that was not prevented): cost = 15 x FP + 120 x FN, on the 800 test orders.

| threshold | TP | FP | FN | TN | precision | recall | F1 | total cost (INR) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.2 | 39 | 65 | 46 | 650 | 0.3750 | 0.4588 | 0.4127 | 6,495 |
| 0.3 | 27 | 21 | 58 | 694 | 0.5625 | 0.3176 | 0.4060 | 7,275 |
| 0.4 | 22 | 7 | 63 | 708 | 0.7586 | 0.2588 | 0.3860 | 7,665 |
| 0.5 | 18 | 1 | 67 | 714 | 0.9474 | 0.2118 | 0.3462 | 8,055 |

**Cheapest threshold: 0.2** (total cost INR 6,495). `src/predict.py` has `RISK_THRESHOLD = 0.2`, which matches.

Because a missed refund costs 8 times as much as an unnecessary check, flagging pays off for any order whose refund probability is above 15 / (15 + 120) = 0.111, below every candidate, so the lowest candidate threshold is the cheapest.

**Limitation:** this threshold was chosen on the test set, as the brief specifies, so the test cost at that threshold is an optimistic estimate of the cost on new orders; a cleaner choice would use cross-validated predictions on the training part.

## 7. Regularization and interpretation

### L1 versus L2 logistic regression

Same standardised training data and the same strength `alpha=1.0` for both, solver **`saga`**.

**Reading this against the brief's `C` and `liblinear`:** scikit-learn 1.10.0 (used here) removed the `penalty` argument of `LogisticRegression` and deprecated `C` in favour of `alpha`, where `alpha = 1/C`, so `alpha=1.0` is the same strength as `C=1.0`; L1 is now selected with `l1_ratio=1.0` (and L2 with `l1_ratio=0.0`). The default `lbfgs` solver still cannot fit L1 and `liblinear` is deprecated in this version, so the L1-capable `saga` solver is used for both fits.

| penalty | coefficients | exactly zero | test ROC AUC |
| --- | --- | --- | --- |
| L2 | 37 | 0 | 0.7891 |
| L1 | 37 | 7 | 0.7912 |

L1 sets 7 coefficients exactly to zero, removing `promised_eta_min`, `value_per_item`, `cuisine_category_north_indian`, `payment_mode_card`, `payment_mode_wallet`, `segment_0`, `segment_1`. L2 shrinks coefficients but leaves every one non-zero.

| feature removed by L1 | L2 | L1 |
| --- | --- | --- |
| promised_eta_min | -0.1686 | 0 |
| value_per_item | 0.0166 | 0 |
| cuisine_category_north_indian | 0.0106 | 0 |
| payment_mode_card | 0.0539 | 0 |
| payment_mode_wallet | 0.0389 | 0 |
| segment_0 | 0.0844 | 0 |
| segment_1 | -0.0061 | 0 |

L1 removing a feature means it adds little once the others are known, not that it is useless on its own: correlated columns are the first to go (for example `promised_eta_min`, whose information `delay_ratio` and `delivery_distance_km` already carry).

### Random forest importance

Out-of-bag score (accuracy on each tree's unseen training rows): 0.9041 for the tuned random forest, 0.9050 for the untuned one. The importances below are for the tuned random forest. Permutation importance is measured on the test set with `scoring="roc_auc"` and 10 repeats, for reporting only; nothing is chosen from it.

| feature | impurity importance | permutation importance (mean ROC AUC drop) | permutation std | no real signal |
| --- | --- | --- | --- | --- |
| delay_min | 0.4178 | 0.0413 | 0.0159 | False |
| delay_ratio | 0.2531 | 0.0567 | 0.0196 | False |
| actual_delivery_min | 0.1630 | 0.0120 | 0.0052 | False |
| restaurant_rating | 0.0602 | 0.0188 | 0.0082 | False |
| value_per_item | 0.0154 | -0.0002 | 0.0014 | True |
| promised_eta_min | 0.0145 | -0.0015 | 0.0016 | True |
| order_hour | 0.0110 | -0.0012 | 0.0010 | True |
| delivery_distance_km | 0.0107 | -0.0017 | 0.0017 | True |
| avg_order_value_inr | 0.0075 | -0.0000 | 0.0012 | True |
| items_count | 0.0074 | 0.0004 | 0.0006 | True |

**Do the top features make business sense?** Yes: the top of the list (`delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`) is how late the order was and how good the restaurant is, the operational failures that make customers ask for money back. Customer descriptors (age, city tier) are not in the top ten, which fits a refund being triggered by what went wrong with this order rather than by who ordered it.

**No real signal** (mean permutation importance not more than two standard deviations above zero): `value_per_item`, `promised_eta_min`, `order_hour`, `delivery_distance_km`, `avg_order_value_inr`, `items_count`. Shuffling them does not lower test ROC AUC, so their impurity importance comes from the forest splitting on many-valued numeric columns, not from information about refunds. The features that do carry signal are `delay_min`, `delay_ratio`, `actual_delivery_min`, `restaurant_rating`.

## 8. Fairness check (city tier)

Champion (tuned XGBoost) on the test set at RISK_THRESHOLD = 0.2, split by `city_tier_metro`.

| group | test orders | positives (refunds) | predicted risky | share predicted risky | recall | precision | mean delay (min) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Metro | 634 | 67 | 72 | 0.1136 | 0.4328 | 0.4028 | 13.9038 |
| Tier-2 | 166 | 18 | 32 | 0.1928 | 0.5556 | 0.3125 | 18.4880 |

| measure | Metro | Tier-2 | absolute gap | acceptable? |
| --- | --- | --- | --- | --- |
| share predicted risky (demographic parity) | 0.1136 | 0.1928 | 0.0792 | yes |
| recall (equalized odds) | 0.4328 | 0.5556 | 0.1227 | no |
| precision | 0.4028 | 0.3125 | 0.0903 | yes |

Gaps above 0.1 are not accepted. On that rule the recall (equalized odds) gap is not acceptable; every other gap is within the limit.

Tier-2 orders are flagged more often, and the Tier-2 group has the higher recall, so Metro refunds are the ones more often missed. Part of the difference is real: Tier-2 test orders are on average 4.6 minutes later, and delay is the strongest refund driver, so a fair model is expected to flag them more. **Mitigation if the gap persists:** choose a separate threshold for each tier on cross-validated training predictions so that recall is equal (a lower threshold for Metro), and re-check the gaps on fresh data.

**These gaps are indicative only.** Tier-2 has 166 test orders and only 18 refunds, so a single Tier-2 refund caught or missed moves its recall by 0.056; a recall gap of 0.123 is about 2.2 orders' worth.

## 9. Versioning

`models/model_v1.pkl` is the best untuned baseline and `models/model_v2.pkl` the champion, both chosen by CV average precision and saved with `joblib`. Each file holds the fitted model together with its exact list of training feature columns, so `src/predict.py` reindexes every input to that list. The registry is `models/model_registry.md`.

| version | file name | training data file | model | model type | key hyperparameters | test ROC AUC | test F1 (threshold 0.5) | CV average precision | date |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | logistic regression | Pipeline(StandardScaler, LogisticRegression) | `alpha=1.0`, `l1_ratio=0.0`, `solver=auto`, `max_iter=2000`, `scaling=StandardScaler in pipeline` | 0.7892 | 0.3429 | 0.4113 | 2026-12-21 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | tuned XGBoost | XGBClassifier | `colsample_bytree=0.6`, `learning_rate=0.03`, `max_depth=2`, `min_child_weight=3`, `n_estimators=200`, `reg_lambda=5`, `subsample=0.8` | 0.7976 | 0.3462 | 0.4135 | 2026-12-21 |
