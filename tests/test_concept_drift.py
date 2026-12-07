"""Concept drift: la regla no dispara con lotes estables y sí cuando cambia la relación X -> y."""

import numpy as np

from hotel_mlops import config as cfg
from hotel_mlops import data as D
from hotel_mlops.concept import RetrainRule, auc
from hotel_mlops.drift import DataDriftDetector
from hotel_mlops.scenarios import inject_concept_drift


def test_rule_needs_consecutive_batches():
    rule = RetrainRule(threshold=0.8, patience=3)
    assert rule.first_alarm([0.85, 0.79, 0.86, 0.79, 0.78, 0.85]) is None  # caídas aisladas = ruido
    assert rule.first_alarm([0.85, 0.79, 0.78, 0.77, 0.85]) == 3


def _batches(parts, n=10):
    test = parts["test"]
    return [test.sample(2000, random_state=100 + i, replace=True) for i in range(n)]


def test_no_alarm_on_stable_batches(model, parts):
    aucs = [auc(model, b) for b in _batches(parts)]
    rule = RetrainRule(threshold=np.mean(aucs) - 0.05)
    assert rule.first_alarm(aucs) is None


def test_alarm_when_relationship_changes(model, parts):
    batches = _batches(parts)
    base = [auc(model, b) for b in batches]
    rule = RetrainRule(threshold=np.mean(base) - 0.05)
    drifted = [inject_concept_drift(b, strength=0.0 if i < 4 else 1.0, seed=i) for i, b in enumerate(batches)]
    aucs = [auc(model, b) for b in drifted]
    assert rule.first_alarm(aucs) == 6  # cambio en el lote 4 -> 3 lotes bajo el umbral -> lote 6


def test_concept_drift_is_invisible_to_data_drift(detector, parts):
    """Mismas entradas, etiquetas distintas: el test de data drift sigue en verde."""
    batch = parts["test"].sample(2000, random_state=42)
    drifted = inject_concept_drift(batch, strength=1.0)
    assert (drifted[cfg.TARGET] != batch[cfg.TARGET]).sum() > 300
    assert not DataDriftDetector.is_red(detector.check(drifted))
    assert D.xy(drifted)[0].equals(D.xy(batch)[0])
