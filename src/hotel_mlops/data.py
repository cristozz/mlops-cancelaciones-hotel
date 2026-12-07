"""Descarga, limpieza y partición de los datos.

Uso:  uv run python -m hotel_mlops.data      (descarga y verifica el CSV)
"""

import hashlib
import urllib.request

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from hotel_mlops import config as cfg

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> None:
    """Descarga el CSV y verifica su SHA-256 (garantiza que todos usan el mismo archivo)."""
    cfg.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    if force or not cfg.RAW_CSV.exists():
        print(f"Descargando {cfg.DATA_URL}")
        urllib.request.urlretrieve(cfg.DATA_URL, cfg.RAW_CSV)
    digest = sha256(cfg.RAW_CSV)
    if digest != cfg.DATA_SHA256:
        raise RuntimeError(f"SHA-256 inesperado: {digest}. Borre el archivo y descargue de nuevo.")
    print(f"OK {cfg.RAW_CSV} sha256={digest[:12]}...")


def load_clean() -> pd.DataFrame:
    """Carga el CSV, aplica la limpieza documentada y agrega `arrival_date`."""
    if not cfg.RAW_CSV.exists():
        download()
    df = pd.read_csv(cfg.RAW_CSV)
    n0 = len(df)

    df["children"] = df["children"].fillna(0).astype(int)  # 4 nulos
    df["meal"] = df["meal"].replace("Undefined", "SC")  # el diccionario dice que son equivalentes
    df = df[(df.adults + df.children + df.babies) > 0]  # 180 reservas sin huéspedes
    df = df[(df.adr >= 0) & (df.adr <= 1000)]  # 2 tarifas imposibles (-6.38 y 5400)
    df = df[(df.market_segment != "Undefined") & (df.distribution_channel != "Undefined")]

    month_num = df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    df["arrival_date"] = pd.to_datetime(
        dict(year=df.arrival_date_year, month=month_num, day=df.arrival_date_day_of_month)
    )
    df = df.sort_values("arrival_date", kind="stable").reset_index(drop=True)
    print(f"Limpieza: {n0} -> {len(df)} filas")
    return df


def booking_groups(df: pd.DataFrame) -> pd.Series:
    """Id de grupo: reservas con las mismas variables y la misma fecha de llegada.

    Un tercio de las filas son copias exactas (reservas de grupo cargadas como filas
    idénticas). Si una copia cae en train y otra en test, el modelo "recuerda" la respuesta:
    con partición aleatoria el AUC en test subía a 0.93, pero en las filas sin gemela en
    train era 0.85 (ver docs/ARQUITECTURA.md, decisión D3).
    """
    return df.groupby(cfg.FEATURES + ["arrival_date"], sort=False, dropna=False).ngroup()


def split_reference(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Particiona el periodo de referencia (llegadas < 2017) en train/val/test POR GRUPOS.

    Las reservas idénticas van juntas a una sola partición (GroupShuffleSplit, semilla fija).
    Proporciones 70/15/15 sobre grupos; la tasa de cancelación queda equilibrada (se verifica
    en tests/test_data.py).
    - train: ajusta los modelos.
    - val:   compara runs y elige el modelo (métrica principal val_roc_auc).
    - test:  solo se usa una vez, para reportar el modelo elegido y como lote "sano" de drift.
    """
    ref = df[df.arrival_date < cfg.REFERENCE_END]
    groups = booking_groups(ref)
    gss = GroupShuffleSplit(n_splits=1, train_size=cfg.SPLIT["train"], random_state=cfg.SEED)
    tr_idx, rest_idx = next(gss.split(ref, groups=groups))
    rest = ref.iloc[rest_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=cfg.SEED)
    va_idx, te_idx = next(gss2.split(rest, groups=groups.iloc[rest_idx]))
    return {"train": ref.iloc[tr_idx], "val": rest.iloc[va_idx], "test": rest.iloc[te_idx]}


def production(df: pd.DataFrame) -> pd.DataFrame:
    """Llegadas de enero a agosto 2017: datos que el modelo 've' después de desplegarse."""
    mask = (df.arrival_date >= cfg.REFERENCE_END) & (df.arrival_date < cfg.PRODUCTION_END)
    return df[mask]


def batches(df: pd.DataFrame, size: int = 2000) -> list[pd.DataFrame]:
    """Corta un DataFrame ordenado por fecha en lotes consecutivos de `size` filas.

    El último lote se descarta si tiene menos de la mitad de filas (métrica poco estable).
    """
    out = [df.iloc[i : i + size] for i in range(0, len(df), size)]
    return [b for b in out if len(b) >= size // 2]


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa X/y. Las numéricas van como float: así la firma del modelo admite nulos
    y decimales (la API recibe JSON, donde 2 y 2.0 deben valer lo mismo)."""
    X = df[cfg.FEATURES].astype({c: "float64" for c in cfg.NUMERIC_FEATURES})
    return X, df[cfg.TARGET]


if __name__ == "__main__":
    download()
    data = load_clean()
    parts = split_reference(data)
    prod = production(data)
    for name, part in {**parts, "production_2017": prod}.items():
        print(f"{name:16s} {len(part):6d} filas  tasa_cancelacion={part[cfg.TARGET].mean():.3f}")
