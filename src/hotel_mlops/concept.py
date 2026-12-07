"""Concept drift: seguimiento de la métrica principal por lote y criterio de reentrenamiento.

Criterio (justificado en docs/DRIFT.md):
  - Nivel esperado: no se usa el AUC de test (partición del mismo periodo, optimista), sino un
    BACKTEST fuera de tiempo: se entrena con llegadas hasta 2016-06 y se mide el AUC en lotes
    sucesivos de 2016-07..12. Eso reproduce lo que el modelo vive en producción (datos futuros).
  - Umbral = media - 2 desviaciones del AUC por lote en el backtest (límite de control clásico).
  - Alarma = AUC bajo el umbral durante `patience` (3) lotes CONSECUTIVOS. Un lote aislado bajo
    el umbral es ruido (≈2,3 % si la métrica es aprox. normal); tres seguidos, ≈1 en 80.000
    si no hay cambio real (0,023³, suponiendo lotes independientes).
  - Al disparar: reentrenar con los últimos `window` lotes etiquetados (la relación nueva),
    registrar como 'challenger' y promover solo si mejora en lotes posteriores.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from hotel_mlops import config as cfg
from hotel_mlops import data as D
from hotel_mlops.drift import psi
from hotel_mlops.model import build_pipeline

BACKTEST_CUT = "2016-07-01"


@dataclass
class RetrainRule:
    threshold: float
    patience: int = 3
    window: int = 4

    def alarms(self, metric: list[float]) -> list[bool]:
        """True en el lote donde se completa una racha de `patience` lotes bajo el umbral."""
        streak, out = 0, []
        for m in metric:
            streak = streak + 1 if m < self.threshold else 0
            out.append(streak >= self.patience)
        return out

    def first_alarm(self, metric: list[float]) -> int | None:
        return next((i for i, a in enumerate(self.alarms(metric)) if a), None)


def backtest_threshold(df: pd.DataFrame, family: str, params: dict, batch_size: int = 2000) -> dict:
    """Entrena con llegadas < BACKTEST_CUT y mide el AUC en lotes temporales posteriores (hasta 2016-12)."""
    ref = df[df.arrival_date < cfg.REFERENCE_END]
    train, future = ref[ref.arrival_date < BACKTEST_CUT], ref[ref.arrival_date >= BACKTEST_CUT]
    model = build_pipeline(family, params).fit(*D.xy(train))
    aucs = np.array([auc(model, b) for b in D.batches(future, batch_size)])
    return {
        "cut": BACKTEST_CUT,
        "n_train": len(train),
        "batch_aucs": aucs.round(4).tolist(),
        "mean": float(aucs.mean()),
        "sd": float(aucs.std(ddof=1)),
        "threshold": float(aucs.mean() - 2 * aucs.std(ddof=1)),
    }


def auc(model, batch: pd.DataFrame) -> float:
    X, y = D.xy(batch)
    return float(roc_auc_score(y, model.predict_proba(X)[:, 1]))


def score_psi(ref_scores: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    """PSI de la distribución de probabilidades predichas (deciles de la referencia).
    Disponible al instante, sin etiquetas: es la señal sustituta mientras llegan las etiquetas."""
    edges = np.quantile(ref_scores, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref_scores, edges)[0] / len(ref_scores)
    s = np.histogram(scores, edges)[0] / len(scores)
    return psi(r, s)


def batch_table(model, batches: list[pd.DataFrame], ref_scores: np.ndarray) -> pd.DataFrame:
    rows = []
    for i, b in enumerate(batches):
        X, y = D.xy(b)
        p = model.predict_proba(X)[:, 1]
        rows.append(
            {
                "batch": i,
                "desde": b.arrival_date.min().date().isoformat(),
                "hasta": b.arrival_date.max().date().isoformat(),
                "n": len(b),
                "roc_auc": float(roc_auc_score(y, p)),
                "tasa_real": float(y.mean()),
                "tasa_predicha": float(p.mean()),
                "psi_scores": score_psi(ref_scores, p),
            }
        )
    return pd.DataFrame(rows)
