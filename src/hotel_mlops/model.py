"""Construcción del pipeline (preprocesamiento + modelo) y métricas.

El preprocesamiento va DENTRO del pipeline que se guarda en MLflow: así la API
recibe datos crudos y no puede aplicar una transformación distinta a la del entrenamiento.
"""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hotel_mlops import config as cfg

# skops (formato por defecto de MLflow 3) solo carga tipos auditados. Estos tres los genera
# scikit-learn al entrenar nuestros propios modelos; los listamos explícitamente porque
# somos el origen de los archivos (obtenidos con skops.io.get_untrusted_types).
SKOPS_TRUSTED_TYPES = [
    "numpy.dtype",
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]

# Requisitos que se guardan junto al modelo en MLflow: solo lo necesario para cargarlo.
# Deben coincidir con services/api/requirements.txt (lo verifica tests/test_consistency.py).
MODEL_PIP_REQUIREMENTS = [
    "scikit-learn==1.9.1",
    "pandas==3.1.2",
    "numpy==2.5.5",
    "skops==0.16.0",
]

FAMILIES = {
    "logreg": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "hist_gb": HistGradientBoostingClassifier,
}

# 8 configuraciones comparables: mismos datos, misma semilla, misma métrica.
# Cada una tiene una "pregunta" que responde (se guarda como descripción del run).
CANDIDATES = [
    (
        "logreg",
        {"C": 0.1, "max_iter": 2000},
        "Baseline lineal con regularización fuerte: ¿cuánto rinde un modelo simple?",
    ),
    ("logreg", {"C": 1.0, "max_iter": 2000}, "Baseline lineal con menos regularización."),
    (
        "random_forest",
        {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 5, "n_jobs": -1},
        "Bosque poco profundo: captura no linealidades con bajo riesgo de sobreajuste.",
    ),
    (
        "random_forest",
        {"n_estimators": 300, "max_depth": 20, "min_samples_leaf": 2, "n_jobs": -1},
        "Bosque profundo: más capacidad, vigilar brecha train-val.",
    ),
    (
        "hist_gb",
        {"learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 31},
        "Gradient boosting con parámetros por defecto razonables.",
    ),
    (
        "hist_gb",
        {"learning_rate": 0.05, "max_iter": 400, "max_leaf_nodes": 63},
        "Boosting más lento y con árboles más grandes.",
    ),
    (
        "hist_gb",
        {"learning_rate": 0.1, "max_iter": 300, "max_depth": 6, "l2_regularization": 1.0},
        "Boosting con profundidad limitada y regularización L2.",
    ),
    (
        "hist_gb",
        {"learning_rate": 0.03, "max_iter": 800, "max_leaf_nodes": 31, "min_samples_leaf": 40},
        "Boosting muy lento con hojas grandes: el más conservador.",
    ),
]


def build_pipeline(family: str, params: dict) -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.001, sparse_output=False)),
        ]
    )
    pre = ColumnTransformer(
        [
            ("num", numeric, cfg.NUMERIC_FEATURES),
            ("cat", categorical, cfg.CATEGORICAL_FEATURES),
        ]
    )
    clf = FAMILIES[family](random_state=cfg.SEED, **params)
    return Pipeline([("preprocess", pre), ("model", clf)])


def evaluate(pipe: Pipeline, X, y, prefix: str, threshold: float = 0.5) -> dict[str, float]:
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        f"{prefix}_roc_auc": roc_auc_score(y, proba),
        f"{prefix}_f1": f1_score(y, pred),
        f"{prefix}_precision": precision_score(y, pred),
        f"{prefix}_recall": recall_score(y, pred),
        f"{prefix}_accuracy": accuracy_score(y, pred),
    }


def run_name(family: str, params: dict) -> str:
    keys = [k for k in params if k not in ("n_jobs", "max_iter") or family == "hist_gb"]
    short = "-".join(f"{k.replace('_', '')[:6]}{params[k]}" for k in keys)
    return f"{family}-{short}"


def safe_auc(y, proba) -> float:
    return float(roc_auc_score(y, proba)) if len(np.unique(y)) == 2 else float("nan")
