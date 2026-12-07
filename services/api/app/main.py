"""Servicio de inferencia: predice la probabilidad de cancelación de una reserva.

El modelo NO viene dentro de la imagen: al arrancar, el servicio resuelve el alias
`models:/<MODEL_NAME>@<MODEL_ALIAS>` en el Model Registry de MLflow, descarga esa versión
y la mantiene en memoria. Mientras no está cargado, /ready responde 503 y Kubernetes
no le envía tráfico.

Endpoints:
  GET  /health   liveness: el proceso está vivo
  GET  /ready    readiness: el modelo está cargado
  GET  /info     pod, versión del modelo y run de origen (trazabilidad)
  POST /predict  lista de reservas -> probabilidad de cancelación
"""

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from mlflow import MlflowClient
from pydantic import BaseModel, Field

MODEL_NAME = os.getenv("MODEL_NAME", "hotel-cancelacion-clf")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.5"))
POD_NAME = os.getenv("POD_NAME", os.getenv("HOSTNAME", "local"))
NODE_NAME = os.getenv("NODE_NAME", "n/d")
AUTOLOAD = os.getenv("MODEL_AUTOLOAD", "1") == "1"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("hotel-api")

MONTHS = Literal[
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


class Booking(BaseModel):
    """Una reserva tal como se conoce en el momento de hacerla (sin variables con fuga)."""

    hotel: Literal["City Hotel", "Resort Hotel"]
    arrival_date_month: MONTHS
    meal: Literal["BB", "HB", "FB", "SC"] = "BB"
    market_segment: Literal[
        "Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"
    ]
    distribution_channel: Literal["TA/TO", "Direct", "Corporate", "GDS"]
    reserved_room_type: Literal["A", "B", "C", "D", "E", "F", "G", "H", "L", "P"] = "A"
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"] = "No Deposit"
    customer_type: Literal["Transient", "Transient-Party", "Contract", "Group"] = "Transient"
    lead_time: int = Field(ge=0, le=800, description="días entre la reserva y la llegada")
    stays_in_weekend_nights: int = Field(0, ge=0, le=30)
    stays_in_week_nights: int = Field(ge=0, le=60)
    adults: int = Field(2, ge=0, le=60)
    children: int = Field(0, ge=0, le=10)
    babies: int = Field(0, ge=0, le=10)
    is_repeated_guest: int = Field(0, ge=0, le=1)
    previous_cancellations: int = Field(0, ge=0, le=50)
    previous_bookings_not_canceled: int = Field(0, ge=0, le=100)
    days_in_waiting_list: int = Field(0, ge=0, le=400)
    adr: float = Field(ge=0, le=1000, description="tarifa media diaria (EUR)")
    required_car_parking_spaces: int = Field(0, ge=0, le=8)
    total_of_special_requests: int = Field(0, ge=0, le=5)


class PredictRequest(BaseModel):
    bookings: list[Booking] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    cancel_probability: float
    will_cancel: bool


class PredictResponse(BaseModel):
    predictions: list[Prediction]
    model_name: str
    model_version: str
    run_id: str
    pod: str


class ModelState:
    """Modelo en memoria + metadatos de trazabilidad (versión y run de MLflow)."""

    def __init__(self):
        self.model = None
        self.version: str | None = None
        self.run_id: str | None = None
        self.loaded_at: str | None = None
        self.last_error: str | None = None

    def set(self, model, version: str, run_id: str):
        self.model, self.version, self.run_id = model, str(version), run_id
        self.loaded_at = datetime.now(UTC).isoformat(timespec="seconds")
        self.last_error = None


state = ModelState()


def load_from_registry() -> None:
    """Resuelve alias -> versión concreta y carga esa versión (no el alias directamente:
    si el alias se mueve durante la descarga, lo reportado y lo servido siguen coincidiendo)."""
    mlflow.set_tracking_uri(TRACKING_URI)
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{mv.version}")
    state.set(model, mv.version, mv.run_id)
    log.info(
        "modelo cargado name=%s alias=%s version=%s run_id=%s", MODEL_NAME, MODEL_ALIAS, mv.version, mv.run_id
    )


def load_with_retry(wait_s: float = 5.0) -> None:
    while state.model is None:
        try:
            load_from_registry()
        except Exception as exc:  # MLflow caído o sin alias: reintentar, /ready sigue en 503
            state.last_error = f"{type(exc).__name__}: {exc}"[:300]
            log.warning("no se pudo cargar el modelo (%s); reintento en %.0fs", state.last_error, wait_s)
            time.sleep(wait_s)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if AUTOLOAD:
        threading.Thread(target=load_with_retry, daemon=True).start()
    yield


app = FastAPI(title="Hotel cancellation API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def pod_header(request, call_next):
    response = await call_next(request)
    response.headers["X-Pod-Name"] = POD_NAME
    return response


@app.get("/health")
def health():
    return {"status": "ok", "pod": POD_NAME}


@app.get("/ready")
def ready(response: Response):
    if state.model is None:
        response.status_code = 503
        return {"ready": False, "pod": POD_NAME, "last_error": state.last_error}
    return {"ready": True, "pod": POD_NAME, "model_version": state.version}


@app.get("/info")
def info():
    return {
        "pod": POD_NAME,
        "node": NODE_NAME,
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": state.version,
        "run_id": state.run_id,
        "loaded_at": state.loaded_at,
        "tracking_uri": TRACKING_URI,
        "threshold": THRESHOLD,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if state.model is None:
        raise HTTPException(status_code=503, detail="modelo aún no cargado")
    X = pd.DataFrame([b.model_dump() for b in req.bookings])
    numeric = X.select_dtypes("number").columns
    X[numeric] = X[numeric].astype("float64")  # mismo tipo que en entrenamiento
    proba = state.model.predict_proba(X)[:, 1]
    log.info("predict n=%d version=%s", len(X), state.version)
    return PredictResponse(
        predictions=[
            Prediction(cancel_probability=round(float(p), 4), will_cancel=bool(p >= THRESHOLD)) for p in proba
        ],
        model_name=MODEL_NAME,
        model_version=state.version,
        run_id=state.run_id,
        pod=POD_NAME,
    )
