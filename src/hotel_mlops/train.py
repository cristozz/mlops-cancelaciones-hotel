"""Experimentación: entrena las configuraciones de `model.CANDIDATES` y registra cada una como run.

Uso:  uv run python -m hotel_mlops.train            (las 8 configuraciones)
      uv run python -m hotel_mlops.train --only 2   (solo las 2 primeras, prueba rápida)

Cada run guarda: parámetros, métricas de train/val, matriz de confusión, datasets usados
y el pipeline completo como modelo MLflow (con firma y ejemplo de entrada).
Las métricas de test NO se registran aquí: se calculan una sola vez sobre el modelo elegido
(ver register.py), para no elegir el modelo mirando test.
"""

import argparse
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from mlflow.models import infer_signature
from sklearn.metrics import ConfusionMatrixDisplay

from hotel_mlops import config as cfg
from hotel_mlops import data as D
from hotel_mlops.model import (
    CANDIDATES,
    MODEL_PIP_REQUIREMENTS,
    SKOPS_TRUSTED_TYPES,
    build_pipeline,
    evaluate,
    run_name,
)


def confusion_figure(pipe, X, y, title: str):
    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_estimator(
        pipe, X, y, ax=ax, display_labels=["no cancela", "cancela"], colorbar=False
    )
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    return fig


def train_one(family, params, description, parts, data_sha) -> str:
    X_tr, y_tr = D.xy(parts["train"])
    X_va, y_va = D.xy(parts["val"])
    name = run_name(family, params)

    with mlflow.start_run(run_name=name, description=description) as run:
        mlflow.set_tags({"model_family": family, "stage": "experimentacion"})
        mlflow.log_params({"model_family": family, **params})
        mlflow.log_params(
            {
                "seed": cfg.SEED,
                "data_sha256": data_sha[:12],
                "n_train": len(X_tr),
                "n_val": len(X_va),
                "n_features": len(cfg.FEATURES),
                "reference_period": f"<{cfg.REFERENCE_END}",
                "split": "GroupShuffleSplit 70/15/15 (reservas idénticas juntas)",
            }
        )
        for split in ("train", "val"):
            ds = mlflow.data.from_pandas(
                parts[split][cfg.FEATURES + [cfg.TARGET]],
                source=cfg.DATA_URL,
                name=f"hotels-{split}",
                targets=cfg.TARGET,
            )
            mlflow.log_input(ds, context="training" if split == "train" else "validation")

        pipe = build_pipeline(family, params)
        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0

        m_tr = evaluate(pipe, X_tr, y_tr, "train")
        m_va = evaluate(pipe, X_va, y_va, "val")
        mlflow.log_metrics(
            {
                **m_tr,
                **m_va,
                "fit_time_s": fit_s,
                "overfit_gap_auc": m_tr["train_roc_auc"] - m_va["val_roc_auc"],
            }
        )
        mlflow.log_figure(confusion_figure(pipe, X_va, y_va, f"{name} (val)"), "confusion_val.png")
        plt.close("all")

        example = X_va.head(5)
        mlflow.sklearn.log_model(
            sk_model=pipe,
            name="model",
            signature=infer_signature(example, pipe.predict_proba(example)[:, 1]),
            input_example=example,
            # MLflow 3 serializa con skops (no ejecuta código al cargar, a diferencia de pickle);
            # hay que declarar explícitamente los tipos no estándar que contiene el pipeline.
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            pip_requirements=MODEL_PIP_REQUIREMENTS,
        )
        print(f"{name:55s} val_roc_auc={m_va['val_roc_auc']:.4f}  ({fit_s:.1f}s)  run={run.info.run_id}")
        return run.info.run_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, default=None, help="entrenar solo las N primeras configuraciones")
    args = ap.parse_args()

    D.download()
    data_sha = D.sha256(cfg.RAW_CSV)
    parts = D.split_reference(D.load_clean())

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(cfg.EXPERIMENT_TRAINING)
    for family, params, description in CANDIDATES[: args.only]:
        train_one(family, params, description, parts, data_sha)


if __name__ == "__main__":
    main()
