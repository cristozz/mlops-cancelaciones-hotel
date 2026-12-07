"""Fixtures compartidas. No necesitan el servidor MLflow: entrenan un modelo chico en memoria."""

import sys
from pathlib import Path

import pytest

from hotel_mlops import data as D
from hotel_mlops.drift import DataDriftDetector
from hotel_mlops.model import build_pipeline

# Permite importar el servicio (services/api/app) desde las pruebas.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "services" / "api"))


@pytest.fixture(scope="session")
def df():
    D.download()
    return D.load_clean()


@pytest.fixture(scope="session")
def parts(df):
    return D.split_reference(df)


@pytest.fixture(scope="session")
def detector(parts):
    # 1000 simulaciones: suficiente para el percentil 99.76 % y rápido en CI (~6 s).
    return DataDriftDetector().fit(parts["train"], parts["val"], n_sim=1000)


@pytest.fixture(scope="session")
def model(parts):
    return build_pipeline("hist_gb", {"learning_rate": 0.1, "max_iter": 150}).fit(*D.xy(parts["train"]))
