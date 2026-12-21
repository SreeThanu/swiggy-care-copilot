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
```

Modules are run with `python -m` so that imports such as `from src.data import clean_orders` resolve from the repository root. The commands for Part F are added here as each Part is built.

`python -m src.text` downloads two free resources automatically the first time it runs (internet needed once, no account or key): the `all-MiniLM-L6-v2` sentence-embedding model from the public Hugging Face hub, and NLTK's WordNet data, which the report uses to compare stemming with lemmatization. Both are cached locally afterwards. PyTorch runs on the CPU with fixed seeds, so reruns give identical weights.

## Repository layout

```text
.
├── README.md
├── requirements.txt              # every third-party import, pinned
├── app.py                        # Part F: FastAPI app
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
│   └── check_part_e.py           # Part E acceptance checks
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
