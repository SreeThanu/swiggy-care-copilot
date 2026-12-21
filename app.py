"""Part F: the Swiggy Care Copilot API.

Start it from the repository root (localhost only):
    uvicorn app:app --host 127.0.0.1 --port 8000

Endpoints:
    GET  /health        status, model version and threshold in use
    POST /predict-risk  one cleaned order -> refund-risk probability and flag
    POST /triage        ticket text -> category and confidence
    POST /ask           message and session_id -> agent answer and trace

A payload that does not match the schema (missing field, wrong type, value
outside the allowed set) is rejected with HTTP 422 and a JSON error body; it
never reaches the models.
"""
# Importing src first runs src/__init__.py, which limits OpenMP to one thread
# before PyTorch or XGBoost load (two OpenMP runtimes crash in one process).
import src  # noqa: F401  (imported for its side effect)
from src.agent import run_agent
from src.config import SECTION_STORE
from src.features import MEMBERSHIP_LEVEL_CODES, ONE_HOT_LEVELS
from src.memory import Memory
from src.predict import (
    DEFAULT_VERSION, RISK_THRESHOLD, load_model, load_segment_lookup, load_segmenter, predict_one,
)
from src.rag import load_store
from src.text import ROUTING_CLASSIFIER, classify_ticket

from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_SESSIONS = 1000


def literal_of(values):
    """A Literal type that accepts exactly the given values."""
    return Literal[tuple(values)]


class Order(BaseModel):
    """One cleaned order: every column of orders_clean.csv except
    refund_requested, which is what the model predicts."""
    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: literal_of(ONE_HOT_LEVELS["city_tier"])
    cuisine_category: literal_of(ONE_HOT_LEVELS["cuisine_category"])
    membership_level: literal_of(MEMBERSHIP_LEVEL_CODES)
    payment_mode: literal_of(ONE_HOT_LEVELS["payment_mode"])
    weather: literal_of(ONE_HOT_LEVELS["weather"])
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(gt=0, lt=120)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool


class RiskResponse(BaseModel):
    order_id: str
    risk_probability: float
    risk_threshold: float
    flagged: bool
    model_version: str


class TicketText(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("text must contain at least one non-space character")
        return value


class TriageResponse(BaseModel):
    category: str
    confidence: float
    classifier: str


class AskRequest(BaseModel):
    """An empty message is allowed here: the agent itself refuses it
    politely, which is part of its tested behaviour."""
    model_config = ConfigDict(extra="forbid")
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class AskResponse(BaseModel):
    session_id: str
    turn: int
    answer: str
    tools_called: list[str]
    rule: str
    trace: list[dict]


SESSIONS: dict[str, Memory] = {}


@asynccontextmanager
async def lifespan(application):
    """Load every model once at start-up, so no request pays the loading cost."""
    load_model(DEFAULT_VERSION)
    load_segment_lookup()
    load_segmenter()
    load_store(SECTION_STORE)
    classify_ticket("warm-up")          # loads the routing classifier and MiniLM
    yield
    SESSIONS.clear()


app = FastAPI(title="Swiggy Care Copilot", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def invalid_payload(request: Request, error: RequestValidationError):
    """Schema errors become HTTP 422 with one entry per invalid field. The
    documentation link pydantic adds to each entry is left out."""
    errors = [{key: value for key, value in entry.items() if key not in ("url", "ctx")}
              for entry in error.errors()]
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(errors)})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    """Any unexpected failure becomes a JSON 500 response; the server keeps running."""
    return JSONResponse(status_code=500,
                        content={"detail": f"internal error: {type(error).__name__}"})


@app.get("/health")
def health():
    """Liveness check with the model version and threshold in use."""
    return {"status": "ok", "model_version": DEFAULT_VERSION, "risk_threshold": RISK_THRESHOLD,
            "routing_classifier": ROUTING_CLASSIFIER, "sessions": len(SESSIONS)}


@app.post("/predict-risk", response_model=RiskResponse)
def predict_risk(order: Order):
    """Refund-risk probability of one cleaned order (Part B model v2)."""
    record = order.model_dump()
    record["order_date"] = order.order_date.isoformat()
    probability = predict_one(record, version=DEFAULT_VERSION)
    return RiskResponse(order_id=order.order_id, risk_probability=probability,
                        risk_threshold=RISK_THRESHOLD, flagged=probability >= RISK_THRESHOLD,
                        model_version=DEFAULT_VERSION)


@app.post("/triage", response_model=TriageResponse)
def triage(ticket: TicketText):
    """Ticket category and confidence from the Part C routing classifier."""
    category, confidence = classify_ticket(ticket.text)
    return TriageResponse(category=category, confidence=confidence, classifier=ROUTING_CLASSIFIER)


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """The Part E agent's answer and trace; one Memory is kept per session_id."""
    if request.session_id not in SESSIONS and len(SESSIONS) >= MAX_SESSIONS:
        SESSIONS.pop(next(iter(SESSIONS)))          # forget the oldest session
    session = SESSIONS.setdefault(request.session_id, Memory())
    result = run_agent(request.message, session)
    return AskResponse(session_id=request.session_id, turn=result["turn"], answer=result["answer"],
                       tools_called=result["tools_called"], rule=result["rule"],
                       trace=result["trace"])
