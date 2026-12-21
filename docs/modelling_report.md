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

**Chosen K = 3.** Inertia always falls as K grows, but going from K=2 to K=3 removes 68.4% of it while going from K=3 to K=4 removes only 22.2%, so K=3 is the elbow. K=3 also has the highest silhouette score (0.7000, against 0.5825 for the next best, K=4), so its clusters are both compact and well separated. Both measures point to the same K, which matches the three customer behaviours visible in the profile below.

### Segment profile

Means are per customer; the refund rate is over that segment's orders.

| segment | name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | orders | refund rate % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Frequent regulars | 412 | 14.00 | 278.58 | 704.57 | 2,605 | 9.90 |
| 1 | Big-basket spenders | 270 | 5.12 | 740.00 | 510.99 | 720 | 12.78 |
| 2 | New occasional customers | 366 | 2.22 | 325.95 | 60.99 | 675 | 11.41 |

Names come from the profile: each segment is named after the column on which it is most extreme (most orders in 90 days; highest average order value; shortest tenure). The mapping is saved in `data/processed/customer_segments.csv` and the fitted scaler and K-Means model in `models/segmenter.pkl`.
