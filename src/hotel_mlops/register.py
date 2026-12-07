"""Registro y promoción de modelos en el Model Registry de MLflow.

Uso:
  uv run python -m hotel_mlops.register --family logreg   mejor run lineal -> nueva versión + production
  uv run python -m hotel_mlops.register                   mejor run global -> nueva versión + production
  uv run python -m hotel_mlops.register --run-id <id> --alias challenger
  uv run python -m hotel_mlops.register --set-alias 1     mueve 'production' a una versión existente
                                                          (promoción o rollback, sin crear versión)
  uv run python -m hotel_mlops.register --status          muestra versiones y alias

Criterio de selección: mayor val_roc_auc entre runs terminados del experimento.
El modelo elegido se evalúa UNA vez en test y esas métricas se agregan a su run.
El servicio consume `models:/hotel-cancelacion-clf@production`; mover el alias y reiniciar
los pods (kubectl rollout restart) cambia el modelo servido sin reconstruir la imagen.
"""

import argparse
import json

import mlflow
from mlflow import MlflowClient

from hotel_mlops import config as cfg
from hotel_mlops import data as D
from hotel_mlops.model import evaluate


def best_run(client: MlflowClient, family: str | None):
    exp = client.get_experiment_by_name(cfg.EXPERIMENT_TRAINING)
    flt = "attributes.status = 'FINISHED'"
    if family:
        flt += f" and params.model_family = '{family}'"
    runs = client.search_runs(
        [exp.experiment_id], flt, order_by=[f"metrics.{cfg.MAIN_METRIC} DESC"], max_results=1
    )
    if not runs:
        raise SystemExit("No hay runs que cumplan el filtro.")
    return runs[0]


def logged_model_uri(run) -> str:
    """En MLflow 3 el modelo es una entidad propia (LoggedModel) vinculada al run que lo creó."""
    models = mlflow.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run.info.run_id}'",
        output_format="list",
    )
    if not models:
        raise SystemExit(f"El run {run.info.run_id} no tiene modelo registrado.")
    return f"models:/{models[0].model_id}"


def test_metrics(client: MlflowClient, run) -> dict[str, float]:
    """Calcula (una sola vez) las métricas de test del run elegido y las guarda en el run."""
    if "test_roc_auc" in run.data.metrics:
        return {k: v for k, v in run.data.metrics.items() if k.startswith("test_")}
    model = mlflow.sklearn.load_model(logged_model_uri(run))
    X_te, y_te = D.xy(D.split_reference(D.load_clean())["test"])
    metrics = evaluate(model, X_te, y_te, "test")
    for k, v in metrics.items():
        client.log_metric(run.info.run_id, k, v)
    return metrics


def register(run, alias: str, client: MlflowClient, evaluate_on_test: bool = True) -> str:
    rid = run.info.run_id
    metrics = dict(run.data.metrics)
    if evaluate_on_test:
        metrics.update(test_metrics(client, run))
    mv = mlflow.register_model(logged_model_uri(run), cfg.MODEL_NAME)
    client.set_registered_model_alias(cfg.MODEL_NAME, alias, mv.version)

    shown = {k: metrics[k] for k in (cfg.MAIN_METRIC, "test_roc_auc", "auc_post_alarma") if k in metrics}
    summary = f"Run {run.info.run_name} ({rid}). " + ", ".join(f"{k}={v:.4f}" for k, v in shown.items()) + "."
    client.update_model_version(cfg.MODEL_NAME, mv.version, description=summary)
    tags = {
        "model_family": run.data.params.get("model_family"),
        "git_commit": run.data.tags.get("mlflow.source.git.commit", "n/d")[:10],
        "origen": run.data.tags.get("trigger", "experimentacion"),
    }
    tags.update({k: f"{v:.4f}" for k, v in shown.items()})
    for key, value in tags.items():
        client.set_model_version_tag(cfg.MODEL_NAME, mv.version, key, value)
    client.update_registered_model(
        cfg.MODEL_NAME,
        description="Clasificador de cancelación de reservas (Hotel Booking Demand). "
        "Entrada: 21 variables de la reserva. Salida: probabilidad de cancelación. "
        "Alias 'production' = versión que sirve el clúster de Kubernetes.",
    )
    print(f"Registrada versión {mv.version} desde run {rid} -> alias '{alias}'. {summary}")
    return mv.version


def status(client: MlflowClient) -> dict:
    versions = client.search_model_versions(f"name = '{cfg.MODEL_NAME}'")
    aliases = client.get_registered_model(cfg.MODEL_NAME).aliases
    state = {
        "model": cfg.MODEL_NAME,
        "aliases": aliases,
        "versions": [
            {"version": v.version, "run_id": v.run_id, "tags": v.tags, "description": v.description}
            for v in sorted(versions, key=lambda v: int(v.version))
        ],
    }
    cfg.REPORTS_DIR.mkdir(exist_ok=True)
    (cfg.REPORTS_DIR / "registry_state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False))
    # Tabla de runs del experimento (evidencia de la comparación, ordenada por la métrica principal)
    runs = mlflow.search_runs(
        experiment_names=[cfg.EXPERIMENT_TRAINING], order_by=[f"metrics.{cfg.MAIN_METRIC} DESC"]
    )
    cols = ["run_id", "tags.mlflow.runName", "params.model_family"] + sorted(
        c for c in runs.columns if c.startswith("metrics.") and not c.startswith("metrics.test_")
    )
    runs[cols].round(4).to_csv(cfg.REPORTS_DIR / "runs_experimento.csv", index=False)
    print(json.dumps(state, indent=2, ensure_ascii=False))
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", help="restringir la selección a una familia (logreg, random_forest, hist_gb)")
    ap.add_argument("--run-id", help="registrar un run concreto en lugar del mejor")
    ap.add_argument("--alias", default=cfg.PRODUCTION_ALIAS)
    ap.add_argument("--set-alias", metavar="VERSION", help="apuntar --alias a una versión ya registrada")
    ap.add_argument("--status", action="store_true", help="solo mostrar versiones y alias")
    args = ap.parse_args()

    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    if args.set_alias:
        client.set_registered_model_alias(cfg.MODEL_NAME, args.alias, args.set_alias)
        print(f"Alias '{args.alias}' -> versión {args.set_alias}")
    elif not args.status:
        run = client.get_run(args.run_id) if args.run_id else best_run(client, args.family)
        register(run, args.alias, client)
    status(client)


if __name__ == "__main__":
    main()
