import numpy as np

from hotel_mlops import config as cfg
from hotel_mlops import data as D


def test_dataset_integrity():
    assert D.sha256(cfg.RAW_CSV) == cfg.DATA_SHA256


def test_no_leaky_columns_in_features():
    assert not set(cfg.EXCLUDED) & set(cfg.FEATURES)


def test_split_has_no_twin_bookings(parts):
    """Ninguna reserva de val/test tiene una copia idéntica en train (fuga corregida)."""
    key = cfg.FEATURES + ["arrival_date"]
    train_keys = set(map(tuple, parts["train"][key].astype(str).to_numpy()))
    for name in ("val", "test"):
        rows = map(tuple, parts[name][key].astype(str).to_numpy())
        assert not any(r in train_keys for r in rows), name


def test_split_is_balanced_and_reproducible(df, parts):
    rates = [p[cfg.TARGET].mean() for p in parts.values()]
    assert np.ptp(rates) < 0.01
    again = D.split_reference(df)
    assert all(parts[k].index.equals(again[k].index) for k in parts)
