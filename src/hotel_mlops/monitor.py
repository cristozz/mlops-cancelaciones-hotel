"""Monitoreo del modelo en producción: data drift y concept drift.

Uso:  uv run python -m hotel_mlops.monitor                       (reportes + runs en MLflow)
      uv run python -m hotel_mlops.monitor --register-challenger (además guarda el modelo
                                                                  reentrenado y lo registra
                                                                  con alias 'challenger')

Evalúa la versión con alias `production` y deja:
  reports/drift/*.csv, *.png, umbrales.json, resumen.json
  experimento MLflow 'hotel-cancelacion-monitoreo': runs data-drift, concept-drift, reentrenamiento-simulado
"""

import argparse
import ast
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature

from hotel_mlops import config as cfg
from hotel_mlops import data as D
from hotel_mlops.concept import RetrainRule, backtest_threshold, batch_table
from hotel_mlops.drift import DataDriftDetector
from hotel_mlops.model import MODEL_PIP_REQUIREMENTS, SKOPS_TRUSTED_TYPES, build_pipeline
from hotel_mlops.scenarios import (
    CONCEPT_START_BATCH,
    concept_strength,
    inject_concept_drift,
    inject_data_drift,
)

OUT = cfg.REPORTS_DIR / "drift"
META_PARAMS = {
    "model_family",
    "seed",
    "data_sha256",
    "n_train",
    "n_val",
    "n_features",
    "reference_period",
    "split",
}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August"]


def production_model(client: MlflowClient):
    mv = client.get_model_version_by_alias(cfg.MODEL_NAME, cfg.PRODUCTION_ALIAS)
    run = client.get_run(mv.run_id)
    family = run.data.params["model_family"]
    params = {}
    for k, v in run.data.params.items():
        if k not in META_PARAMS:
            try:
                params[k] = ast.literal_eval(v)
            except (ValueError, SyntaxError):
                params[k] = v
    model = mlflow.sklearn.load_model(f"models:/{cfg.MODEL_NAME}/{mv.version}")
    print(f"Modelo en producción: v{mv.version} ({family} {params}) run={mv.run_id}")
    return model, mv, family, params


# ---------------------------------------------------------------- data drift
def data_drift(parts, prod) -> dict:
    print("Data drift: calibrando umbrales (2000 lotes simulados por variable)...")
    det = DataDriftDetector().fit(parts["train"], parts["val"], n_sim=2000)
    det.save_thresholds(OUT / "umbrales.json")

    sample = parts["test"].sample(det.batch_size, random_state=cfg.SEED)
    sano, inyectado = det.check(sample), det.check(inject_data_drift(sample))
    sano.to_csv(OUT / "data_drift_lote_sano.csv", index=False)
    inyectado.to_csv(OUT / "data_drift_lote_inyectado.csv", index=False)

    # 2017 real contra el MISMO MES del periodo de referencia (aísla la estacionalidad)
    print("Data drift: 2017 contra el mismo mes de la referencia...")
    tr, va = parts["train"], parts["val"]
    ratios = {}
    for m in MONTHS:
        dm = DataDriftDetector().fit(
            tr[tr.arrival_date_month == m], va[va.arrival_date_month == m], n_sim=1000
        )
        rep = dm.check(prod[prod.arrival_date_month == m].sample(dm.batch_size, random_state=cfg.SEED))
        ratios[m[:3]] = rep.set_index("feature")["ratio"]
    heat = pd.DataFrame(ratios).drop(index="arrival_date_month")
    heat = heat.loc[heat.max(axis=1).sort_values(ascending=False).index]
    heat.round(2).to_csv(OUT / "data_drift_2017_mensual.csv")
    plot_heatmap(heat, OUT / "data_drift_2017_mensual.png")

    return {
        "umbral_cuantil": det.thresholds()["quantile"],
        "lote_sano_rojo": det.is_red(sano),
        "lote_sano_variables_en_rojo": sano.loc[sano.drift, "feature"].tolist(),
        "lote_inyectado_rojo": det.is_red(inyectado),
        "lote_inyectado_variables_en_rojo": inyectado.loc[inyectado.drift, "feature"].tolist(),
        "meses_2017_en_rojo": int((heat > 1).any(axis=0).sum()),
        "variables_2017_en_rojo_por_mes": {c: int((heat[c] > 1).sum()) for c in heat.columns},
    }


def plot_heatmap(heat: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(heat.clip(upper=5).to_numpy(), cmap="Reds", vmin=0, vmax=5, aspect="auto")
    ax.set_xticks(range(heat.shape[1]), heat.columns)
    ax.set_yticks(range(heat.shape[0]), heat.index, fontsize=8)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            v = heat.iat[i, j]
            ax.text(
                j,
                i,
                f"{v:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > 3 else "black",
                fontweight="bold" if v > 1 else "normal",
            )
    fig.colorbar(im, ax=ax, label="estadístico / umbral (>1 = deriva)")
    ax.set_title("Data drift 2017 vs mismo mes de 2015-16 (lotes de 2000 reservas)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- concept drift
def concept_drift(model, family, params, df, parts, prod) -> tuple[dict, pd.DataFrame, object]:
    print("Concept drift: backtest fuera de tiempo para fijar el umbral...")
    bt = backtest_threshold(df, family, params)
    rule = RetrainRule(threshold=bt["threshold"])

    ref_scores = model.predict_proba(D.xy(parts["test"])[0])[:, 1]
    batches = D.batches(prod)
    sim_batches = [
        inject_concept_drift(b, concept_strength(i), seed=cfg.SEED + i) for i, b in enumerate(batches)
    ]

    real = batch_table(model, batches, ref_scores)
    sim = batch_table(model, sim_batches, ref_scores)
    table = real[["batch", "desde", "hasta", "n"]].copy()
    table["fuerza_cambio"] = [concept_strength(i) for i in table.batch]
    table["auc_real"] = real.roc_auc
    table["alarma_real"] = rule.alarms(real.roc_auc.tolist())
    table["auc_simulado"] = sim.roc_auc
    table["alarma_simulado"] = rule.alarms(sim.roc_auc.tolist())
    table["tasa_real"], table["tasa_simulada"], table["tasa_predicha"] = (
        real.tasa_real,
        sim.tasa_real,
        real.tasa_predicha,
    )
    table["psi_scores"] = real.psi_scores  # igual en ambos escenarios: las entradas no cambian

    alarm = rule.first_alarm(sim.roc_auc.tolist())
    retrained, alternatives = None, {}
    if alarm is not None:
        window = sim_batches[alarm - rule.window + 1 : alarm + 1]
        print(f"Alarma en lote {alarm}: reentrenando con los lotes {alarm - rule.window + 1}-{alarm}...")
        retrained = build_pipeline(family, params).fit(*D.xy(pd.concat(window)))
        after = batch_table(retrained, sim_batches[alarm + 1 :], ref_scores)
        table.loc[table.batch > alarm, "auc_reentrenado"] = after.roc_auc.to_numpy()
        # Alternativas de ventana, para justificar la elegida (mismos lotes posteriores)
        reference = pd.concat(parts.values())
        options = {
            "historico_completo_mas_2017": pd.concat([reference, *sim_batches[: alarm + 1]]),
            "solo_2017_hasta_alarma": pd.concat(sim_batches[: alarm + 1]),
        }
        alternatives = {
            name: float(
                batch_table(
                    build_pipeline(family, params).fit(*D.xy(d)), sim_batches[alarm + 1 :], ref_scores
                ).roc_auc.mean()
            )
            for name, d in options.items()
        }

    table.to_csv(OUT / "concept_drift_lotes.csv", index=False)
    plot_concept(table, rule, bt, alarm, OUT / "concept_drift.png")

    post = table.batch > (alarm if alarm is not None else len(table))
    summary = {
        "backtest": bt,
        "regla": {
            "umbral": rule.threshold,
            "lotes_consecutivos": rule.patience,
            "ventana_reentreno": rule.window,
        },
        "real_2017": {
            "auc_media": float(table.auc_real.mean()),
            "auc_min": float(table.auc_real.min()),
            "alarma": rule.first_alarm(table.auc_real.tolist()),
        },
        "simulado": {
            "inicio_cambio_lote": CONCEPT_START_BATCH,
            "inicio_cambio_fecha": table.desde[CONCEPT_START_BATCH],
            "alarma_lote": alarm,
            "alarma_fecha": table.hasta[alarm] if alarm is not None else None,
            "auc_v_produccion_post_alarma": float(table.auc_simulado[post].mean())
            if alarm is not None
            else None,
            "auc_reentrenado_post_alarma": float(table.auc_reentrenado[post].mean())
            if alarm is not None
            else None,
            "auc_alternativas_de_ventana": alternatives,
        },
    }
    return summary, table, retrained


def plot_concept(t: pd.DataFrame, rule: RetrainRule, bt: dict, alarm, path) -> None:
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    x = t.batch
    ax.plot(x, t.auc_real, "o-", color="gray", label="2017 real (sin cambio de concepto)")
    ax.plot(x, t.auc_simulado, "o-", color="tab:red", label="2017 con cambio de concepto simulado")
    if "auc_reentrenado" in t:
        ax.plot(x, t.auc_reentrenado, "o-", color="tab:green", label="modelo reentrenado tras la alarma")
    ax.axhline(
        rule.threshold, ls="--", color="black", label=f"umbral {rule.threshold:.3f} (backtest media − 2σ)"
    )
    ax.axhline(
        bt["mean"], ls=":", color="black", alpha=0.6, label=f"nivel esperado {bt['mean']:.3f} (backtest)"
    )
    ax.axvline(CONCEPT_START_BATCH - 0.5, color="tab:orange", alpha=0.6)
    ax.text(
        CONCEPT_START_BATCH - 0.4,
        0.97,
        "inicio del cambio",
        color="tab:orange",
        fontsize=8,
        va="top",
        transform=ax.get_xaxis_transform(),
    )
    if alarm is not None:
        ax.plot(alarm, t.auc_simulado[alarm], "X", ms=14, color="black")
        ax.annotate(
            f"alarma: {rule.patience} lotes seguidos bajo el umbral",
            (alarm, t.auc_simulado[alarm]),
            xytext=(10, -25),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set_ylabel("ROC-AUC del lote")
    ax.set_title("Concept drift: métrica principal por lote de 2000 reservas (llegadas 2017)", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)
    ax2.plot(x, t.psi_scores, "s-", color="tab:blue")
    ax2.set_ylabel("PSI de\npredicciones", fontsize=8)
    ax2.set_title(
        "Señal sin etiquetas (igual en ambos escenarios: el cambio de concepto no la mueve)", fontsize=8
    )
    ax2.set_xticks(x[::2], t.desde[::2], rotation=30, fontsize=7)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- MLflow
def log_to_mlflow(mv, dd: dict, cd: dict, table: pd.DataFrame, retrained, family, params, register: bool):
    mlflow.set_experiment(cfg.EXPERIMENT_MONITORING)
    tags = {"model_version": mv.version, "model_run_id": mv.run_id}

    with mlflow.start_run(
        run_name="data-drift",
        tags=tags,
        description="KS (continuas) y PSI (discretas/categóricas) con umbral calibrado por simulación.",
    ):
        mlflow.log_params({"alpha": 0.05, "batch_size": 2000, "n_sim": 2000})
        mlflow.log_metrics(
            {
                "lote_sano_rojo": int(dd["lote_sano_rojo"]),
                "lote_inyectado_rojo": int(dd["lote_inyectado_rojo"]),
                "meses_2017_en_rojo": dd["meses_2017_en_rojo"],
            }
        )
        for f in [
            "umbrales.json",
            "data_drift_lote_sano.csv",
            "data_drift_lote_inyectado.csv",
            "data_drift_2017_mensual.csv",
            "data_drift_2017_mensual.png",
        ]:
            mlflow.log_artifact(OUT / f)

    with mlflow.start_run(
        run_name="concept-drift",
        tags=tags,
        description="ROC-AUC por lote 2017: real vs cambio de concepto simulado; regla de reentrenamiento.",
    ):
        mlflow.log_params(
            {
                "umbral": round(cd["regla"]["umbral"], 4),
                "lotes_consecutivos": cd["regla"]["lotes_consecutivos"],
                "ventana_reentreno": cd["regla"]["ventana_reentreno"],
                "backtest_cut": cd["backtest"]["cut"],
            }
        )
        for row in table.itertuples():
            m = {"auc_real": row.auc_real, "auc_simulado": row.auc_simulado, "umbral": cd["regla"]["umbral"]}
            if "auc_reentrenado" in table and not np.isnan(row.auc_reentrenado):
                m["auc_reentrenado"] = row.auc_reentrenado
            mlflow.log_metrics(m, step=int(row.batch))
        mlflow.log_artifact(OUT / "concept_drift_lotes.csv")
        mlflow.log_artifact(OUT / "concept_drift.png")
        mlflow.log_artifact(OUT / "resumen.json")

    if retrained is None or not register:  # el modelo reentrenado solo se guarda si se va a registrar
        return
    with mlflow.start_run(
        run_name="reentrenamiento-simulado",
        tags={**tags, "trigger": "concept_drift_simulado"},
        description="Reentrenado con los últimos lotes etiquetados tras la alarma (escenario simulado).",
    ) as run:
        mlflow.log_params(
            {"model_family": family, **params, "ventana_lotes": cd["regla"]["ventana_reentreno"]}
        )
        mlflow.log_metric("auc_post_alarma", cd["simulado"]["auc_reentrenado_post_alarma"])
        example = D.xy(D.production(D.load_clean()).head(5))[0]
        mlflow.sklearn.log_model(
            sk_model=retrained,
            name="model",
            input_example=example,
            signature=infer_signature(example, retrained.predict_proba(example)[:, 1]),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            pip_requirements=MODEL_PIP_REQUIREMENTS,
        )
        rid = run.info.run_id
    if register:
        from hotel_mlops.register import register as reg

        reg(MlflowClient().get_run(rid), "challenger", MlflowClient(), evaluate_on_test=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--register-challenger", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(cfg.MLFLOW_TRACKING_URI)
    client = MlflowClient()
    model, mv, family, params = production_model(client)

    df = D.load_clean()
    parts, prod = D.split_reference(df), D.production(df)
    dd = data_drift(parts, prod)
    cd, table, retrained = concept_drift(model, family, params, df, parts, prod)
    summary = {"modelo": {"version": mv.version, "run_id": mv.run_id}, "data_drift": dd, "concept_drift": cd}
    (OUT / "resumen.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    log_to_mlflow(mv, dd, cd, table, retrained, family, params, args.register_challenger)
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
