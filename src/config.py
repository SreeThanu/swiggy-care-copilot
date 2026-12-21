"""Project paths and shared constants.

The project root is declared once, here, and every other module builds its
paths from it. Moving the repository to another machine needs no path edits.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

ORDERS_RAW = RAW_DIR / "orders.csv"
TICKETS_RAW = RAW_DIR / "tickets.csv"
POLICIES_RAW = RAW_DIR / "policies.md"

ORDERS_CLEAN = PROCESSED_DIR / "orders_clean.csv"
ORDERS_FEATURES = PROCESSED_DIR / "orders_features.csv"

DATA_AUDIT_REPORT = DOCS_DIR / "data_audit.md"
EDA_REPORT = DOCS_DIR / "eda_findings.md"

# Part B
ORDERS_MODEL = PROCESSED_DIR / "orders_model.csv"
CUSTOMER_SEGMENTS = PROCESSED_DIR / "customer_segments.csv"
SEGMENTER = MODELS_DIR / "segmenter.pkl"
SEGMENT_RESULTS = MODELS_DIR / "segment_results.json"
TRAIN_RESULTS = MODELS_DIR / "train_results.json"
MODEL_FILES = {"v1": MODELS_DIR / "model_v1.pkl", "v2": MODELS_DIR / "model_v2.pkl"}
MODEL_REGISTRY = MODELS_DIR / "model_registry.md"
MODELLING_REPORT = DOCS_DIR / "modelling_report.md"

# Part C
TEXT_RESULTS = MODELS_DIR / "text_results.json"
TICKET_TFIDF_MODEL = MODELS_DIR / "ticket_tfidf_v1.pkl"
TICKET_MLP_MODEL = MODELS_DIR / "ticket_mlp_v1.pt"
TEXT_REPORT = DOCS_DIR / "text_report.md"

# Part D
SECTION_STORE = PROCESSED_DIR / "policy_store_sections.jsonl"
FIXED_STORE = PROCESSED_DIR / "policy_store_fixed.jsonl"
RAG_RESULTS = MODELS_DIR / "rag_results.json"
RAG_REPORT = DOCS_DIR / "rag_report.md"
SYSTEM_PROMPT = PROMPTS_DIR / "system_prompt.md"

# Part E
AGENT_RESULTS = MODELS_DIR / "agent_results.json"
AGENT_REPORT = DOCS_DIR / "agent_report.md"

# Part F
API_RESULTS = MODELS_DIR / "api_results.json"
API_LOG = DOCS_DIR / "api_log.md"
BATCH_SCORES = PROCESSED_DIR / "orders_risk_scores.csv"
API_HOST = "127.0.0.1"
API_PORT = 8000

# Sentence embeddings (Parts C, D and E). Downloaded once from the public
# Hugging Face hub on first use, then loaded from the local cache.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

TARGET = "refund_requested"
RANDOM_STATE = 42
