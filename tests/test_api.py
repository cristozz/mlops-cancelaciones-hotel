"""Servicio de inferencia con un modelo inyectado (sin MLflow)."""

import json
import os
from pathlib import Path

import pytest

os.environ["MODEL_AUTOLOAD"] = "0"  # en pruebas no se conecta al registro
from app import main as api  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

EXAMPLE = json.loads((Path(__file__).resolve().parents[1] / "examples" / "reservas.json").read_text())


@pytest.fixture
def client(model):
    api.state.set(model, version="99", run_id="test-run")
    yield TestClient(api.app)
    api.state.model = None


def test_health_and_pod_header(client):
    r = client.get("/health")
    assert r.status_code == 200 and "X-Pod-Name" in r.headers


def test_not_ready_without_model():
    api.state.model = None
    r = TestClient(api.app).get("/ready")
    assert r.status_code == 503


def test_predict_returns_probability_and_traceability(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert len(body["predictions"]) == len(EXAMPLE["bookings"])
    assert all(0 <= p["cancel_probability"] <= 1 for p in body["predictions"])
    assert body["model_version"] == "99" and body["run_id"] == "test-run"
    # la reserva lejana por agencia online debe ser más riesgosa que la directa con pedidos especiales
    assert body["predictions"][0]["cancel_probability"] > body["predictions"][1]["cancel_probability"]


@pytest.mark.parametrize("field,value", [("lead_time", -5), ("hotel", "Hotel X"), ("adr", 5000)])
def test_invalid_input_is_rejected(client, field, value):
    bad = {"bookings": [{**EXAMPLE["bookings"][0], field: value}]}
    assert client.post("/predict", json=bad).status_code == 422
