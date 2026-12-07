"""Detección de data drift: compara cada variable de un lote nuevo contra el baseline de entrenamiento.

Pruebas por tipo de variable (justificación completa en docs/DRIFT.md):
  - Continuas  -> estadístico D de Kolmogorov-Smirnov: distancia máxima entre las dos
                  distribuciones acumuladas. No supone forma de la distribución.
  - Discretas y categóricas -> PSI (Population Stability Index): compara la proporción
                  de cada categoría. KS no aplica a categorías sin orden, y con valores
                  discretos (0, 1, 2...) los empates lo vuelven poco fiable.

Umbral: no se usa un número de manual. Se calibra empíricamente:
  1. Se simulan `n_sim` lotes "sanos" del mismo tamaño muestreando la partición de validación
     (mismo origen que train, nunca vista por el baseline). Se muestrean GRUPOS de reservas
     idénticas completos, no filas sueltas: un lote real trae grupos enteros, y muestrear filas
     subestimaba la variabilidad (9 de 30 lotes sanos daban falsa alarma).
  2. Para cada variable se calcula su estadístico en cada lote: es la variación esperable
     solo por azar de muestreo.
  3. Umbral = percentil (1 - alpha/k) de esa distribución, con k = nº de variables
     (corrección de Bonferroni). Con alpha = 0.05 la probabilidad de que un lote sano
     dispare al menos una alarma es <= 5 %, aunque se revisen 21 variables a la vez.
Un lote está en ROJO si alguna variable supera su umbral.
"""

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from hotel_mlops import config as cfg
from hotel_mlops import data as D

OTHER = "__otra__"
EPS = 1e-4


def ks_statistic(ref_sorted: np.ndarray, x: np.ndarray) -> float:
    """D de KS de dos muestras. Igual a scipy.stats.ks_2samp(...).statistic, pero reutiliza la
    referencia ya ordenada (miles de veces más rápido al calibrar)."""
    x = np.sort(x)
    points = np.concatenate([np.unique(ref_sorted), x])
    cdf_ref = np.searchsorted(ref_sorted, points, side="right") / len(ref_sorted)
    cdf_x = np.searchsorted(x, points, side="right") / len(x)
    return float(np.max(np.abs(cdf_ref - cdf_x)))


def psi(ref_props: np.ndarray, batch_props: np.ndarray) -> float:
    """PSI = sum((p_lote - p_ref) * ln(p_lote / p_ref)). 0 = idénticas; crece con la diferencia."""
    r = np.clip(ref_props, EPS, None)
    b = np.clip(batch_props, EPS, None)
    return float(np.sum((b - r) * np.log(b / r)))


@dataclass
class FeatureBaseline:
    name: str
    test: str  # "ks" o "psi"
    threshold: float = float("nan")
    ref_sorted: np.ndarray | None = None  # ks
    categories: list[str] = field(default_factory=list)  # psi
    ref_props: np.ndarray | None = None  # psi

    def encode(self, values: pd.Series) -> np.ndarray:
        """Convierte valores a índices de categoría; las no vistas en el baseline van a OTHER."""
        index = {c: i for i, c in enumerate(self.categories)}
        other = index[OTHER]
        return values.astype(str).map(index).fillna(other).astype(int).to_numpy()

    def statistic(self, values: pd.Series) -> float:
        if self.test == "ks":
            return ks_statistic(self.ref_sorted, values.to_numpy(dtype=float))
        counts = np.bincount(self.encode(values), minlength=len(self.categories))
        return psi(self.ref_props, counts / counts.sum())


class DataDriftDetector:
    def __init__(self, alpha: float = 0.05, batch_size: int = 2000, min_category_share: float = 0.005):
        self.alpha = alpha
        self.batch_size = batch_size
        self.min_category_share = min_category_share
        self.features: dict[str, FeatureBaseline] = {}

    # ---------- baseline ----------
    def fit(self, reference: pd.DataFrame, null_pool: pd.DataFrame, n_sim: int = 2000, seed: int = cfg.SEED):
        """reference: datos de entrenamiento. null_pool: datos del mismo origen para calibrar umbrales."""
        for f in cfg.DRIFT_CONTINUOUS:
            self.features[f] = FeatureBaseline(
                f, "ks", ref_sorted=np.sort(reference[f].to_numpy(dtype=float))
            )
        for f in cfg.DRIFT_DISCRETE:
            share = reference[f].astype(str).value_counts(normalize=True)
            cats = sorted(share[share >= self.min_category_share].index.tolist()) + [OTHER]
            fb = FeatureBaseline(f, "psi", categories=cats)
            counts = np.bincount(fb.encode(reference[f]), minlength=len(cats))
            fb.ref_props = counts / counts.sum()
            self.features[f] = fb

        rng = np.random.default_rng(seed)
        samples = [self._group_sample(null_pool, rng) for _ in range(n_sim)]
        q = 1 - self.alpha / len(self.features)
        for f, fb in self.features.items():
            pool = null_pool[f]
            codes = fb.encode(pool) if fb.test == "psi" else pool.to_numpy(dtype=float)
            sims = np.empty(n_sim)
            for i, idx in enumerate(samples):
                sample = codes[idx]
                if fb.test == "ks":
                    sims[i] = ks_statistic(fb.ref_sorted, sample)
                else:
                    sims[i] = psi(
                        fb.ref_props, np.bincount(sample, minlength=len(fb.categories)) / len(sample)
                    )
            fb.threshold = float(np.quantile(sims, q))
        return self

    def _group_sample(self, pool: pd.DataFrame, rng) -> np.ndarray:
        """Posiciones de filas de un lote simulado: grupos completos al azar hasta `batch_size` filas."""
        if not hasattr(self, "_groups_cache") or self._groups_cache[0] is not pool:
            codes = D.booking_groups(pool).to_numpy()
            order = np.argsort(codes, kind="stable")
            sizes = np.bincount(codes)
            self._groups_cache = (pool, order, np.r_[0, np.cumsum(sizes)[:-1]], sizes)
        _, order, starts, sizes = self._groups_cache
        picked = rng.integers(0, len(sizes), self.batch_size)  # siempre alcanza: cada grupo >= 1 fila
        n = np.searchsorted(np.cumsum(sizes[picked]), self.batch_size) + 1
        idx = np.concatenate([order[starts[g] : starts[g] + sizes[g]] for g in picked[:n]])
        return idx[: self.batch_size]

    # ---------- chequeo ----------
    def check(self, batch: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for f, fb in self.features.items():
            stat = fb.statistic(batch[f])
            ratio = stat / fb.threshold if fb.threshold > 0 else (np.inf if stat > 0 else 0.0)
            row = {
                "feature": f,
                "test": fb.test.upper(),
                "statistic": stat,
                "threshold": fb.threshold,
                "ratio": ratio,
                "drift": stat > fb.threshold,
            }
            if fb.test == "ks":  # p-valor asintótico, solo informativo
                row["p_value"] = stats.ks_2samp(fb.ref_sorted, batch[f].to_numpy(dtype=float)).pvalue
            rows.append(row)
        return pd.DataFrame(rows).sort_values("ratio", ascending=False).reset_index(drop=True)

    @staticmethod
    def is_red(report: pd.DataFrame) -> bool:
        return bool(report["drift"].any())

    # ---------- persistencia (los umbrales viajan junto al modelo en MLflow) ----------
    def thresholds(self) -> dict:
        return {
            "alpha": self.alpha,
            "batch_size": self.batch_size,
            "quantile": 1 - self.alpha / len(self.features),
            "features": {
                f: {"test": fb.test, "threshold": round(fb.threshold, 5)} for f, fb in self.features.items()
            },
        }

    def save_thresholds(self, path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.thresholds(), indent=2))
