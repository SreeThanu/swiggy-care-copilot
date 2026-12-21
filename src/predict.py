"""Parts B and F: load the refund-risk model and score orders.

RISK_THRESHOLD is the cheapest threshold in the cost table of
docs/modelling_report.md section 6 (FP INR 15, FN INR 120), chosen on the
test set as the brief allows. The Part B acceptance checks assert that it
equals the cheapest threshold in models/train_results.json.
"""

RISK_THRESHOLD = 0.2
