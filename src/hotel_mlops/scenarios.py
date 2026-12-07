"""Escenarios de deriva inyectada deliberadamente (para pruebas y simulación).

Son funciones puras y deterministas (semilla explícita): las pruebas automatizadas y el
reporte usan exactamente las mismas perturbaciones.
"""

import numpy as np
import pandas as pd

from hotel_mlops import config as cfg

# Data drift: cambia la distribución de las ENTRADAS.
DATA_DRIFT_FEATURES = ["lead_time", "adr", "market_segment"]


def inject_data_drift(batch: pd.DataFrame, seed: int = cfg.SEED) -> pd.DataFrame:
    """Simula un cambio de mercado: reservas con más anticipación, tarifas 25 % más altas
    y la mitad de las reservas migrando a agencias online."""
    rng = np.random.default_rng(seed)
    out = batch.copy()
    out["lead_time"] = (out["lead_time"] * 1.5 + 15).round()
    out["adr"] = out["adr"] * 1.25
    move = rng.random(len(out)) < 0.5
    out.loc[move, "market_segment"] = "Online TA"
    return out


# Concept drift: las entradas quedan IGUALES, cambia la relación entrada -> etiqueta.
def concept_drift_mask(batch: pd.DataFrame) -> pd.Series:
    """Segmento afectado por la nueva política: reservas por agencia online con >= 30 días de antelación."""
    return (batch["market_segment"] == "Online TA") & (batch["lead_time"] >= 30)


def inject_concept_drift(batch: pd.DataFrame, strength: float, seed: int = cfg.SEED) -> pd.DataFrame:
    """Simula que las agencias online lanzan 'cancelación gratuita': en el segmento afectado,
    una fracción `strength` de las reservas que NO se cancelaban pasa a cancelarse.
    Las variables de entrada no cambian: el modelo no tiene cómo verlo sin etiquetas."""
    rng = np.random.default_rng(seed)
    out = batch.copy()
    eligible = concept_drift_mask(out) & (out[cfg.TARGET] == 0)
    flip = eligible & (rng.random(len(out)) < strength)
    out.loc[flip, cfg.TARGET] = 1
    return out
