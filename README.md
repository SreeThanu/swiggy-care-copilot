# Swiggy Care Copilot

## Overview

The Swiggy Care Copilot is one Python repository that helps a food-delivery care team act before customers complain. It predicts which orders are likely to end in a refund, routes each incoming care ticket to the right queue, and answers policy questions by quoting the exact policy from the care handbook. These pieces are joined into a tool-using agent with memory and served through a local API.

The system is built in six connected Parts, each importing the code, data and models of the ones before it:

| Part | What it adds |
| --- | --- |
| A | Repository, data audit, cleaning and feature engineering |
| B | Customer segments and the refund-risk model |
| C | Ticket text classification |
| D | Policy retrieval and grounded answers (RAG) with a mock LLM |
| E | Care agent with tools and memory |
| F | Local API, batch vs real-time prediction, model card |

All data is synthetic. It is produced by `src/generate_data.py` with a fixed seed and imitates the structure of a food-delivery care operation; it is not Swiggy's data and contains no real customer information. Everything runs offline and for free: no API keys, paid services or cloud deployment.

## Setup

Python 3.13 in a fresh environment:

```bash
conda create -n swiggy-care python=3.13 -y
conda activate swiggy-care
pip install -r requirements.txt
```

On macOS, also run `brew install libomp` once (XGBoost needs it from Part B onwards).

## How to reproduce

Run these from the repository root, in this order. Each command regenerates the files listed beside it.

```bash
python src/generate_data.py     # data/raw/orders.csv, data/raw/tickets.csv, data/raw/policies.md
python -m src.data              # data/processed/orders_clean.csv
python -m src.features          # data/processed/orders_features.csv
python -m src.part_a_reports    # docs/data_audit.md, docs/eda_findings.md
python -m src.segments          # data/processed/customer_segments.csv, data/processed/orders_model.csv, models/segmenter.pkl
python -m src.train             # models/model_v1.pkl, models/model_v2.pkl, models/train_results.json (about 1 minute)
python -m src.part_b_reports    # docs/modelling_report.md, models/model_registry.md
python -m src.check_part_b      # Part B acceptance checks: prints PASS/FAIL for each, writes nothing
python -m src.text              # models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt, models/text_results.json
python -m src.part_c_reports    # docs/text_report.md
python -m src.check_part_c      # Part C acceptance checks: prints PASS/FAIL for each, writes nothing
python -m src.rag               # data/processed/policy_store_sections.jsonl, policy_store_fixed.jsonl, models/rag_results.json
python -m src.llm               # adds MIN_SCORE evidence, prompt demo and hallucination check to models/rag_results.json
python -m src.part_d_reports    # docs/rag_report.md
python -m src.check_part_d      # Part D acceptance checks: prints PASS/FAIL for each, writes nothing
python -m src.tools             # records one example call of each agent tool in models/agent_results.json
python -m src.agent             # rule table, example traces, 12-turn session, refusals and scenarios into models/agent_results.json
python -m src.part_e_reports    # docs/agent_report.md
python -m src.check_part_e      # Part E acceptance checks: prints PASS/FAIL for each, writes nothing
python -m src.api_log           # starts the API, logs real requests, times predict_one/predict_batch: models/api_results.json, data/processed/orders_risk_scores.csv
python -m src.part_f_reports    # docs/api_log.md
python -m src.part_f_readme     # the README sections from Results summary to Responsible AI checklist
python -m src.check_part_f      # Part F acceptance checks: prints PASS/FAIL for each, writes nothing
```

`python -m src.api_log` needs port 8000 free: it starts the server itself and stops it at the end. To run the API by hand instead (it listens on this computer only):

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

It serves `GET /health`, `POST /predict-risk`, `POST /triage` and `POST /ask`; FastAPI's interactive documentation is at the `/docs` path of the same address. Request and response examples are in `docs/api_log.md`.

Modules are run with `python -m` so that imports such as `from src.data import clean_orders` resolve from the repository root.

`python -m src.text` downloads two free resources automatically the first time it runs (internet needed once, no account or key): the `all-MiniLM-L6-v2` sentence-embedding model from the public Hugging Face hub, and NLTK's WordNet data, which the report uses to compare stemming with lemmatization. Both are cached locally afterwards. PyTorch runs on the CPU with fixed seeds, so reruns give identical weights.

## Repository layout

```text
.
├── README.md
├── requirements.txt              # every third-party import, pinned
├── app.py                        # Part F: FastAPI app (/health, /predict-risk, /triage, /ask)
├── data/
│   ├── raw/                      # generator output, never edited
│   └── processed/                # every derived file
├── notebooks/                    # optional exploration, not graded
├── src/
│   ├── config.py                 # project root and paths, declared once
│   ├── reporting.py              # Markdown table helper for docs/
│   ├── generate_data.py          # the brief's generator, unchanged
│   ├── data.py                   # Part A: loading, audit, EDA helpers, cleaning
│   ├── features.py               # Part A: feature engineering
│   ├── part_a_reports.py         # Part A: writes data_audit.md and eda_findings.md
│   ├── segments.py               # Part B: customer segments (K-Means)
│   ├── train.py                  # Part B: split, models, tuning, threshold, fairness, versions
│   ├── part_b_reports.py         # Part B: writes modelling_report.md and model_registry.md
│   ├── predict.py                # Parts B and F: load_model, predict_one, predict_batch
│   ├── check_part_b.py           # Part B acceptance checks
│   ├── embeddings.py             # Parts C to E: all-MiniLM-L6-v2 sentence embeddings (CPU)
│   ├── text.py                   # Part C: cleaning, TF-IDF, classifiers, classify_ticket
│   ├── part_c_reports.py         # Part C: writes text_report.md
│   ├── check_part_c.py           # Part C acceptance checks
│   ├── rag.py                    # Part D: chunkers, cosine_sim, plain-file store, retrieve, retrieval evaluation
│   ├── llm.py                    # Part D: build_prompt, mock_llm, MIN_SCORE, answer, hallucination check
│   ├── part_d_reports.py         # Part D: writes rag_report.md
│   ├── check_part_d.py           # Part D acceptance checks
│   ├── tools.py                  # Part E: get_order_details, check_delay_compensation, predict_refund_risk, search_policy
│   ├── memory.py                 # Part E: conversation buffer, key facts, vector memory, 150-token buffer view
│   ├── agent.py                  # Part E: run_agent, rule table, scripted session, scenarios
│   ├── part_e_reports.py         # Part E: writes agent_report.md
│   ├── check_part_e.py           # Part E acceptance checks
│   ├── api_log.py                # Part F: runs the API and logs real requests; batch vs real-time timing
│   ├── part_f_reports.py         # Part F: writes api_log.md
│   ├── part_f_readme.py          # Part F: writes the README sections from Results summary on
│   └── check_part_f.py           # Part F acceptance checks
├── models/                       # serialized models and model_registry.md
├── prompts/
│   └── system_prompt.md          # Part D
└── docs/
    ├── data_audit.md             # Part A
    ├── eda_findings.md           # Part A
    ├── modelling_report.md       # Part B
    ├── text_report.md            # Part C
    ├── rag_report.md             # Part D
    ├── agent_report.md           # Part E
    └── api_log.md                # Part F
```

## Versions used

| Component | Version |
| --- | --- |
| Python | 3.13.18 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |

With these versions the generator reproduces the brief's reference table exactly: `orders.csv` has 4,080 rows and 21 columns with 80 exact duplicates (4,000 unique orders, 1,048 customers), 169 missing `restaurant_rating` and 195 missing `customer_age` cells, and 427 refunds (10.675%); `tickets.csv` has 900 rows, 150 per category; `policies.md` has 12 policies. The full package list with pinned versions is in `requirements.txt`.

**Platform and date-stamp differences on rerun.**

- The committed results were produced on macOS (Apple Silicon M2) with Python 3.13.18 and the versions in `requirements.txt`.
- An independent rerun of Parts A and B on Linux x86-64 with the same pins reproduced Part A byte for byte and passed all 20 Part B checks with every decision unchanged (K = 3, same segments, the tuned XGBoost champion with the same hyperparameters, logistic regression as v1, `RISK_THRESHOLD = 0.2`, same fairness table). Random-forest and XGBoost metrics differed only in the third or fourth decimal place (for example, champion test ROC AUC 0.7964 against 0.7976), which is normal floating-point variation across platforms.
- Rerunning Part B on a different day also changes the training-date stamp in `models/model_v1.pkl`, `models/model_v2.pkl`, `models/model_registry.md` and `docs/modelling_report.md`; the models and predictions are otherwise identical.

<!-- Part F sections: written by python -m src.part_f_readme; do not edit by hand -->

## Results summary

Every value below is read from the results files and checked against the report named beside it by `python -m src.part_f_readme` (test-set values unless stated).

| Part | result | value | report |
| --- | --- | --- | --- |
| B | Champion (tuned XGBoost): 5-fold CV average precision, mean | 0.4135 | `docs/modelling_report.md` |
| B | Champion: test ROC AUC | 0.7976 | `docs/modelling_report.md` |
| B | Champion: test precision / recall / F1 at threshold 0.5 | 0.9474 / 0.2118 / 0.3462 | `docs/modelling_report.md` |
| B | Champion: test precision / recall / F1 at RISK_THRESHOLD 0.2 | 0.3750 / 0.4588 / 0.4127 | `docs/modelling_report.md` |
| B | Champion: test cost at RISK_THRESHOLD 0.2 (INR) | 6,495 | `docs/modelling_report.md` |
| C | TF-IDF + logistic regression: test macro-F1 | 0.9500 | `docs/text_report.md` |
| C | MiniLM embeddings + PyTorch network: test macro-F1 (used for routing) | 0.9778 | `docs/text_report.md` |
| D | hit@1 / hit@3, semantic, section chunks | 10/12 (83.3%) / 11/12 (91.7%) | `docs/rag_report.md` |
| D | hit@1 / hit@3, semantic, fixed-size chunks | 10/12 (83.3%) / 11/12 (91.7%) | `docs/rag_report.md` |
| D | hit@1 / hit@3, keyword baseline, section chunks | 5/12 (41.7%) / 6/12 (50.0%) | `docs/rag_report.md` |
| D | In-scope questions answered with the correct policy ID | 10 of 12 | `docs/rag_report.md` |
| D | In-scope questions wrongly refused (MIN_SCORE 0.21) | 0 of 12 | `docs/rag_report.md` |
| D | Out-of-scope questions refused | 3 of 3 | `docs/rag_report.md` |
| E | Agent scenarios matching the expected values | 8 of 8 | `docs/agent_report.md` |
| F | predict_one: average of 100 calls (ms) | 4.43 | `docs/api_log.md` |
| F | predict_batch: all 4,000 orders, one call (ms) | 21.7 | `docs/api_log.md` |

## Model card

### Models

- **Refund-risk model** `models/model_v2.pkl` (version v2): tuned XGBoost trained on 3,200 orders of `data/processed/orders_model.csv`, flagging an order when its probability is at or above RISK_THRESHOLD = 0.2. The registry is `models/model_registry.md`.
- **Ticket router**: embedding_mlp (MiniLM sentence embeddings and a small PyTorch network), six categories.
- **Policy retrieval**: MiniLM embeddings of the 12 policy sections, cosine similarity, refusal below MIN_SCORE = 0.21, answers from a deterministic mock LLM.

### Intended use

Help a food-delivery care team act early: rank orders by refund risk so a person can check the risky ones, route incoming tickets to the right queue, and answer customers' policy questions with the policy ID cited. It is a decision aid for care staff. It is not meant to approve or reject refunds by itself, to judge individual customers, or to be used on real customer data without retraining and a new evaluation.

### Data

All data is **synthetic**, produced by `src/generate_data.py` with a fixed seed: 4,000 orders after removing duplicates, 427 refunds (10.7%), 1,048 customers, 900 labelled tickets and 12 policies. It contains no real person's information. Cleaning and features are described in `docs/data_audit.md`.

### Metrics

See the Results summary above; full tables are in `docs/modelling_report.md`, `docs/text_report.md`, `docs/rag_report.md` and `docs/agent_report.md`.

### Fairness (Part B, Metro against Tier-2, test set, threshold 0.2)

| group | share predicted risky | recall | precision |
| --- | --- | --- | --- |
| Metro | 0.1136 | 0.4328 | 0.4028 |
| Tier-2 | 0.1928 | 0.5556 | 0.3125 |
| gap | 0.0792 | 0.1227 | 0.0903 |
| within 0.1 | yes | no | yes |

Tier-2 orders are flagged more often, with higher recall and lower precision than Metro orders. The recall gap exceeds the 0.1 limit while the other two gaps are within it. Tier-2 orders are also later on average (18.5 against 13.9 minutes); since delay drives the model, that may explain part of the difference (`docs/modelling_report.md` section 8).

### Known limitations

- **Synthetic data.** Every metric describes data from `src/generate_data.py`, not real customers; it says nothing about how the models would do on a real care operation.
- **The ticket classifier misroutes conversational messages.** It was trained on complaint tickets, so chat messages get confident-looking but wrong categories: turn 1 "Hi, I am Aarav from Pune." is classed `late_delivery` (0.34); turn 3 "Will I get any compensation for it?" is classed `refund_status` (0.67); scenario 1 "ORD000266 was delivered so late, what do I get?" is classed `wrong_or_missing_item` (0.50). The Part E agent does not rely on the category for these (an order ID or a lateness word decides), but any new route that trusts the category inherits this.
- **Retrieval misses.** With section chunks, Q1 ("My food reached after an hour, do I get anything for the wait?") retrieves P04 instead of P01 (score 0.446); Q12 ("Nobody solved my issue for three days, who do I talk to?") retrieves P03 instead of P12 (score 0.332). Both scores clear MIN_SCORE, so these are answered with the wrong policy rather than refused (`docs/rag_report.md` sections 4 and 6).
- **Choices made on the test set.** RISK_THRESHOLD = 0.2 was picked as the cheapest threshold on the test set, and the ticket routing classifier was picked by test macro-F1 (the two exceptions the brief allows); the test metrics of both are therefore slightly optimistic.
- **MIN_SCORE = 0.21 was chosen on the same 15 questions it is evaluated on**, so its margin on new questions is likely smaller than the report shows.
- **Small Tier-2 sample.** Tier-2 has 166 test orders and only 18 refunds, so the fairness gaps are indicative only; one refund caught or missed moves Tier-2 recall by 0.056.
- **Statistics computed on all rows.** The median fills for `restaurant_rating` (169 missing cells) and `customer_age` (195 missing cells) were computed on all 4,000 orders, and the customer segments (scaler and K-Means, K = 3) on all 1,048 customers, before the train/test split. Test rows therefore influenced two inputs of the model; the effect is small but it is a leak.
- **Low recall.** At RISK_THRESHOLD the champion still misses 54% of refunds, so a missing flag is not evidence that an order is safe.
- **Mock LLM.** Answers are the first context chunk quoted, not generated text; they are grounded but not conversational.

### Human oversight

Policy P12 sets the rule: "Orders flagged as high refund risk are reviewed by a human before any automatic rejection." In this system the refund-risk flag only puts an order on a list for a care executive; no code path rejects a refund or a customer automatically. A person must review any flagged order before an action against the customer, any compensation outside P01's fixed amounts, and any answer the agent refused or answered with a policy the customer disputes.

## Monitoring and retraining

Signals to compute every week from the batch scores, the routed tickets and the API log, with the baseline each is compared with and the trigger that starts retraining (retraining reruns the Part B or Part C commands on the new data, registers the result as a new version, and replaces the live model only if it beats the current one on cross-validation):

| signal | baseline in this data | retraining trigger |
| --- | --- | --- |
| weekly refund rate | 10.7% | outside 7.7% to 13.7% for two weeks in a row |
| delivery delay distribution | median 12 min; 8.6% of orders 30+ min late | share 30+ min late moves by more than 5 percentage points over a week (top features by importance: delay_min, delay_ratio) |
| ticket category mix (routing output) | 16.7% per category (6 categories) | any category's share moves by more than 10 points, or a sample of routed tickets shows macro-F1 below 0.90 (retrain the router) |
| refund-model ROC AUC on newly labelled orders | 0.7976 on the test set | below 0.75 on a month of labelled orders |
| share of /ask questions refused ("No policy found") | 0 of 12 in-scope questions refused | above 20% in a week, or any policy text changes: re-run `python -m src.rag` (re-embedding, no retraining) |

## Versioning

- **Git** holds everything that is text written by people or small enough to review: the code in `src/` and `app.py`, `requirements.txt`, `prompts/`, the reports in `docs/`, the model registry and the results JSON files.
- **A data-and-model version control system such as DVC** should hold the large or binary artefacts that change whenever data changes: `data/raw/`, `data/processed/` (cleaned orders, features, segments, policy vector stores, batch scores) and `models/*.pkl` and `models/*.pt`. Git then stores only small pointer files with their hashes. In this repository they are committed to Git directly, because the brief needs everything inside one repository and every file is small.
- **Why code alone cannot reproduce a model.** `models/model_v2.pkl` is the result of the code *and* one exact version of `data/processed/orders_model.csv` (and, behind it, of the raw data, the fill medians and the customer segments). Run the same code on a different data version and the split, the medians, the segments and therefore the weights all change. Library versions, seeds and the downloaded MiniLM weights matter too. Reproducing a model needs the code commit, the data version and the pinned environment together, which is what Git plus DVC plus `requirements.txt` record.

## Responsible AI checklist

| item | status | evidence or reason |
| --- | --- | --- |
| Data representativeness | not met | The data is synthetic, so it cannot represent real customers; Tier-2 cities are 20.4% of orders, which leaves a small Tier-2 test sample (Model card, Known limitations). |
| Missing data and outliers handled | met | `docs/data_audit.md` sections 5.3 (median fills) and 5.4 (high-value outliers flagged, not deleted). |
| Bias evaluated on all groups | met | Met for city tier: both groups (Metro and Tier-2) were evaluated on share predicted risky, recall and precision (`docs/modelling_report.md` section 8). The recall gap 0.1227 exceeds the 0.10 limit and is flagged there with a mitigation (a separate threshold per tier, chosen on cross-validated training predictions). Other attributes (payment mode, membership level, customer segment) were not evaluated. |
| Stability under cross-validation | met | 5-fold stratified CV for every model; the champion scores 0.4135 ± 0.0547 average precision (`docs/modelling_report.md` sections 4 and 5). |
| Explainability | met | L1/L2 coefficients and permutation importance (`docs/modelling_report.md` section 7); every agent answer cites its policy or [MEMORY] and has a full trace (`docs/agent_report.md`). |
| Privacy | met | Synthetic data only, no real personal information; the API listens on 127.0.0.1 only; no keys or external services; session memory lives only in the server process. |
| Human oversight for high-risk decisions | met | Model card, Human oversight: the risk model only flags, and a person reviews flagged orders before any action (policy P12). |
| Continuous monitoring | not met | Signals and triggers are specified (Monitoring and retraining), but nothing is deployed, so no monitoring job runs yet. |

<!-- end of generated Part F sections -->
