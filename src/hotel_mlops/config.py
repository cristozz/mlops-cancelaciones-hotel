"""Configuración central: rutas, semilla, columnas y nombres de MLflow.

Todo lo que otro módulo necesite saber sobre los datos o el registro sale de aquí,
para que entrenamiento, API, pruebas y drift usen exactamente las mismas definiciones.
"""

import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "hotels.csv"
REPORTS_DIR = ROOT / "reports"

# Fuente: Antonio, Almeida & Nunes (2019), "Hotel booking demand datasets",
# Data in Brief 22:41-49 (CC BY 4.0). Copia estable publicada por TidyTuesday.
DATA_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
    "data/2020/2020-02-11/hotels.csv"
)
DATA_SHA256 = "7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06"

SEED = 42
TARGET = "is_canceled"

# Periodos: el modelo se entrena con llegadas hasta 2016; 2017 simula "producción".
REFERENCE_END = "2017-01-01"  # exclusivo
PRODUCTION_END = "2017-09-01"  # exclusivo (el dataset termina en agosto 2017)
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}

NUMERIC_FEATURES = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]
CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columnas descartadas y por qué (se citan en docs/ARQUITECTURA.md).
EXCLUDED = {
    "reservation_status": "fuga directa: contiene el resultado (Canceled/Check-Out)",
    "reservation_status_date": "fuga: fecha del desenlace de la reserva",
    "assigned_room_type": "se conoce al llegar, no al reservar",
    "booking_changes": "se acumula después de reservar",
    "country": "sospecha de fuga (PRT cancela 57% vs 24% resto) y alta cardinalidad",
    "agent": "identificador de alta cardinalidad con 14% de nulos",
    "company": "identificador con 94% de nulos",
    "arrival_date_year": "tendencia temporal: no generaliza a años futuros",
    "arrival_date_week_number": "redundante con el mes",
    "arrival_date_day_of_month": "ruido sin relación causal esperada",
}

# Tipo de variable para el análisis de data drift (ver docs/DRIFT.md):
# continuas -> Kolmogorov-Smirnov; discretas y categóricas -> PSI.
DRIFT_CONTINUOUS = [
    "lead_time",
    "adr",
    "stays_in_week_nights",
    "stays_in_weekend_nights",
    "days_in_waiting_list",
]
DRIFT_DISCRETE = [f for f in FEATURES if f not in DRIFT_CONTINUOUS]

# MLflow
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT_TRAINING = "hotel-cancelacion"
EXPERIMENT_MONITORING = "hotel-cancelacion-monitoreo"
MODEL_NAME = "hotel-cancelacion-clf"
PRODUCTION_ALIAS = "production"
MAIN_METRIC = "val_roc_auc"
