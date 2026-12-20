"""Serve the existing order-intelligence models."""

from __future__ import annotations

import json
import hashlib
import os
import threading
import time
import uuid

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from pydantic import BaseModel, ConfigDict, Field

from src.recommender import fit_recommender
from src.features import NUMERIC, CATEGORICAL
from mlops.monitoring import Monitor
from mlops.governance import oversight_band


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

LOG_PATH = Path(os.environ.get(
    "ORDER_API_LOG",
    str(ROOT / "logs/partE/requests.jsonl"),
))

LOG_LOCK = threading.Lock()

LABELS = {
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
}


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: int = Field(gt=0)
    customer_id: int = Field(gt=0)
    restaurant_id: int = Field(gt=0)

    order_ts: datetime
    city: str = Field(min_length=1, max_length=50)

    items: int = Field(gt=0, le=1000)
    order_value_inr: float = Field(
        ge=0, le=1_000_000, allow_inf_nan=False
    )
    distance_km: float = Field(
        gt=0, le=100, allow_inf_nan=False
    )
    prep_time_min: float = Field(
        gt=0, le=240, allow_inf_nan=False
    )
    rider_load: float = Field(
        ge=0, le=100, allow_inf_nan=False
    )

    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: int = Field(ge=1, le=3000)
    k: int = Field(default=5, ge=1, le=5)


class TicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=2000)


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)


def native(value):
    """Convert numerical results to JSON-compatible values."""

    if isinstance(value, np.generic):
        return native(value.item())

    if isinstance(value, np.ndarray):
        return native(value.tolist())

    if isinstance(value, pd.DataFrame):
        return native(value.to_dict("records"))

    if isinstance(value, dict):
        return {
            str(key): native(item)
            for key, item in value.items()
        }

    if isinstance(value, (tuple, list)):
        return [native(item) for item in value]

    return value


def selected_threshold():
    content = json.loads(
        (MODEL_DIR / "cancel_threshold.json").read_text()
    )

    values = [
        content[key]
        for key in ("threshold", "selected_threshold", "best_threshold")
        if key in content
    ]

    if not values or len(set(values)) != 1:
        raise RuntimeError("Cancellation threshold is ambiguous")

    threshold = float(values[0])

    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise RuntimeError("Invalid cancellation threshold")

    return threshold


def probability(model, frame):
    classes = list(model.classes_)

    if 1 not in classes:
        raise RuntimeError("Cancellation positive class missing")

    result = model.predict_proba(frame)[:, classes.index(1)]

    if (
        not np.isfinite(result).all()
        or np.any(result < 0)
        or np.any(result > 1)
    ):
        raise RuntimeError("Invalid cancellation probability")

    return result


class OrderService:

    def __init__(self):
        self.eta = joblib.load(
            MODEL_DIR / "eta_pipeline.joblib"
        )

        self.cancel = joblib.load(
            MODEL_DIR / "cancel_pipeline.joblib"
        )

        self.threshold = selected_threshold()
        self.versions = {
            "eta": hashlib.sha256(
                (MODEL_DIR / "eta_pipeline.joblib").read_bytes()
            ).hexdigest()[:12],
            "cancel": hashlib.sha256(
                (MODEL_DIR / "cancel_pipeline.joblib").read_bytes()
            ).hexdigest()[:12],
        }

        experiments = pd.read_csv(
            ROOT / "experiments/experiment_log.csv"
        )
        final = experiments.loc[experiments.run_id.eq("FINAL")]
        assert len(final) == 1

        validation_rmse = float(final.val_rmse.iloc[0])

        # Empirical squared-error bound from the recorded validation run.
        # This is not an individual prediction interval.
        self.eta_confidence = max(
            0.0, 1.0 - validation_rmse ** 2 / 100.0
        )

        self.monitor = Monitor(
            os.environ.get(
                "ORDER_PREDICTION_LOG",
                str(ROOT / "logs/predictions.jsonl"),
            )
        )

        cities = pd.read_csv(
            DATA_DIR / "train_imputed.csv",
            usecols=["city"],
        ).city.dropna().unique()

        self.cities = {
            str(city).strip().casefold(): str(city)
            for city in cities
        }

        if "bengaluru" in self.cities:
            self.cities["bangalore"] = self.cities["bengaluru"]

        ratings = pd.read_csv(DATA_DIR / "interactions.csv")
        self.recommender = fit_recommender(ratings)

        self.support_lock = threading.RLock()

        from app.support import get_assistant

        self.support = get_assistant()

    def frame(self, order):
        row = order.model_dump()

        city = row["city"].strip().casefold()

        if city not in self.cities:
            raise HTTPException(
                status_code=422,
                detail="Unsupported city",
            )

        row["city"] = self.cities[city]

        timestamp = pd.Timestamp(row["order_ts"])

        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert(
                "Asia/Kolkata"
            ).tz_localize(None)

        row["order_ts"] = timestamp

        return pd.DataFrame([row])

    def predict_eta(self, order):
        result = float(
            self.eta.predict(self.frame(order))[0]
        )

        if not np.isfinite(result) or result <= 0:
            raise RuntimeError("Invalid ETA prediction")

        return {
            "eta_minutes": result,
            "model_version": self.versions["eta"],
        }

    def predict_cancel(self, order):
        p = float(
            probability(self.cancel, self.frame(order))[0]
        )

        band = oversight_band(p)

        return {
            "cancellation_probability": p,
            "threshold": self.threshold,
            "predicted_cancelled": int(p >= self.threshold),
            "oversight_band": band,
            "model_version": self.versions["cancel"],
        }


@asynccontextmanager
async def lifespan(application):
    application.state.service = OrderService()
    yield


app = FastAPI(
    title="Order Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_failure(request, exc):
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request fields"},
    )


@app.middleware("http")
async def request_metrics(request: Request, call_next):
    started = time.perf_counter_ns()
    request_id = uuid.uuid4().hex

    try:
        response = await call_next(request)

    except Exception:
        response = JSONResponse(
            status_code=500,
            content={"detail": "Service execution failed"},
        )

    elapsed = (
        time.perf_counter_ns() - started
    ) / 1_000_000

    route = request.scope.get("route")

    record = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "request_id": request_id,
        "method": request.method,
        "route": getattr(route, "path", "unmatched"),
        "status": response.status_code,
        "latency_ms": round(elapsed, 4),
    }

    LOG_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with LOG_LOCK:
        with LOG_PATH.open("a", encoding="utf-8") as output:
            output.write(
                json.dumps(record, allow_nan=False) + "\n"
            )

    if request.url.path in {
        "/predict/eta", "/predict/cancel", "/predict/cancel-risk",
    }:
        request.app.state.service.monitor.record(
            getattr(route, "path", "unmatched"),
            response.status_code,
            elapsed,
            getattr(request.state, "prediction_record", None),
        )

    response.headers["X-Request-ID"] = request_id

    return response


@app.get("/")
def index():
    return {"message": "Welcome to the Order Intelligence Platform"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    service = request.app.state.service
    features = list(NUMERIC + CATEGORICAL)

    return {
        "models": {
            "eta": {
                "name": type(service.eta.named_steps["model"]).__name__,
                "version": service.versions["eta"],
                "features": features,
            },
            "cancel_risk": {
                "name": type(service.cancel.named_steps["model"]).__name__,
                "version": service.versions["cancel"],
                "features": features,
            },
        }
    }


@app.post("/predict/eta")
def predict_eta(order: OrderRequest, request: Request):
    service = request.app.state.service
    result = service.predict_eta(order)

    request.state.prediction_record = {
        "model_version": result["model_version"],
        "prediction": result["eta_minutes"],
        "confidence": service.eta_confidence,
    }

    return result


def cancel_result(order, request):
    result = request.app.state.service.predict_cancel(order)
    p = result["cancellation_probability"]
    flag = result["predicted_cancelled"]

    request.state.prediction_record = {
        "model_version": result["model_version"],
        "prediction": {"probability": p, "flag": flag},
        "confidence": p if flag else 1 - p,
        "flag": flag,
    }

    return result


@app.post("/predict/cancel")
def predict_cancel_legacy(order: OrderRequest, request: Request):
    return cancel_result(order, request)


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderRequest, request: Request):
    result = cancel_result(order, request)

    return {
        "cancel_probability": result["cancellation_probability"],
        "flag": result["predicted_cancelled"],
        "threshold": result["threshold"],
        "model_version": result["model_version"],
        "oversight_band": result["oversight_band"],
    }


@app.post("/recommend")
def recommend(order: RecommendationRequest, request: Request):
    service = request.app.state.service

    recommendations = service.recommender.recommend(
        order.user_id, k=order.k
    )

    return {
        "recommendations": native(recommendations)
    }


@app.post("/support/triage")
def triage(ticket: TicketRequest, request: Request):
    from app.support import template

    service = request.app.state.service

    with service.support_lock:
        category = service.support.classify_ticket(
            ticket.text,
            template("triage_few_shot.txt"),
        )

    category = category if category in LABELS else None

    return {
        "category": category,
        "review_required": category is None,
    }


@app.post("/support/ask")
@app.post("/support/answer")
def answer(question: QuestionRequest, request: Request):
    service = request.app.state.service

    with service.support_lock:
        result = service.support.answer(
            question.question,
            guard=True,
        )

    return {
        "answer": str(result["answer"]),
        "refused": bool(result["refused"]),
        "sources": list(result["sources"]),
        "guardrails": native(result["guardrails"]),
    }
