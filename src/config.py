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

TARGET = "refund_requested"
RANDOM_STATE = 42
