"""Entrenamiento y servicio deben hablar el mismo idioma: columnas, categorías y versiones."""

import re
import tomllib
import typing
from pathlib import Path

from app.main import Booking

from hotel_mlops import config as cfg
from hotel_mlops.model import MODEL_PIP_REQUIREMENTS

ROOT = Path(__file__).resolve().parents[1]


def test_api_schema_matches_training_features():
    assert set(Booking.model_fields) == set(cfg.FEATURES)


def test_api_accepts_every_category_seen_in_training(parts):
    for col in cfg.CATEGORICAL_FEATURES:
        allowed = set(typing.get_args(Booking.model_fields[col].annotation))
        seen = set(parts["train"][col].unique())
        assert seen <= allowed, (col, seen - allowed)


def _pins(text: str) -> dict[str, str]:
    return dict(re.findall(r"^([a-zA-Z0-9_.\-]+)==([^\s;]+)", text, re.M))


def test_service_requirements_match_model_and_project():
    service = _pins((ROOT / "services" / "api" / "requirements.txt").read_text())
    for req in MODEL_PIP_REQUIREMENTS:
        name, version = req.split("==")
        assert service.get(name) == version, name
    project = _pins(
        "\n".join(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"])
    )
    assert service["mlflow-skinny"] == project["mlflow"]
