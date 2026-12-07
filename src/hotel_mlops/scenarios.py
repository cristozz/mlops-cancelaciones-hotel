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
CONCEPT_START_BATCH = 8  # primer lote afectado (mediados de abril 2017)
CONCEPT_STEP = 0.25  # la fracción afectada crece 25 puntos por lote hasta 100 %


def concept_drift_mask(batch: pd.DataFrame) -> pd.Series:
    """Segmento afectado: reservas por agencia online con >= 30 días de antelación (~30-50 % de un lote)."""
    return (batch["market_segment"] == "Online TA") & (batch["lead_time"] >= 30)


def concept_strength(batch_index: int) -> float:
    """Rampa gradual: 0 antes del cambio, luego 0.25, 0.50, 0.75 y 1.0."""
    return float(min(max(0.0, CONCEPT_STEP * (batch_index - CONCEPT_START_BATCH + 1)), 1.0))


def inject_concept_drift(batch: pd.DataFrame, strength: float, seed: int = cfg.SEED) -> pd.DataFrame:
    """Invierte la etiqueta en una fracción `strength` del segmento afectado.

    Historia: la agencia online cambia sus condiciones (p. ej. reubica automáticamente a quien
    reservó con anticipación y cobra a quien cancela tarde): en ese segmento, los perfiles que
    antes cancelaban ahora se quedan y viceversa. Las variables de entrada NO cambian, por eso
    ningún test de data drift puede detectarlo: solo la métrica con etiquetas reales.
    """
    rng = np.random.default_rng(seed)
    out = batch.copy()
    flip = concept_drift_mask(out) & (rng.random(len(out)) < strength)
    out.loc[flip, cfg.TARGET] = 1 - out.loc[flip, cfg.TARGET]
    return out
