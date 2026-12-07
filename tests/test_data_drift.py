"""Data drift: VERDE con datos del mismo origen, ROJO con deriva inyectada."""

import numpy as np
import pytest
from scipy import stats

from hotel_mlops.drift import DataDriftDetector, ks_statistic, psi
from hotel_mlops.scenarios import DATA_DRIFT_FEATURES, inject_data_drift


def test_ks_matches_scipy(parts):
    ref = np.sort(parts["train"]["lead_time"].to_numpy(float))
    x = parts["test"]["lead_time"].sample(2000, random_state=0).to_numpy(float)
    assert ks_statistic(ref, x) == pytest.approx(stats.ks_2samp(ref, x).statistic)


def test_psi_is_zero_for_identical_distributions():
    p = np.array([0.2, 0.3, 0.5])
    assert psi(p, p) == pytest.approx(0.0)
    assert psi(p, np.array([0.5, 0.3, 0.2])) > 0.25


def test_same_origin_batch_is_green(detector, parts):
    batch = parts["test"].sample(2000, random_state=42)
    report = detector.check(batch)
    assert not DataDriftDetector.is_red(report), report[report.drift]


def test_false_alarm_rate_is_controlled(detector, parts):
    """Con alpha=0.05 y Bonferroni se esperan <=5 % de lotes sanos en rojo; toleramos 3 de 30."""
    reds = sum(
        DataDriftDetector.is_red(detector.check(parts["test"].sample(2000, random_state=s)))
        for s in range(30)
    )
    assert reds <= 3


def test_injected_drift_is_red_and_points_to_the_right_features(detector, parts):
    batch = inject_data_drift(parts["test"].sample(2000, random_state=42))
    report = detector.check(batch)
    assert DataDriftDetector.is_red(report)
    flagged = set(report.loc[report.drift, "feature"])
    assert set(DATA_DRIFT_FEATURES) <= flagged
    assert len(flagged - set(DATA_DRIFT_FEATURES)) <= 1  # sin falsas alarmas en las demás


@pytest.mark.parametrize(
    "feature,transform",
    [
        ("adr", lambda s: s * 1.15),  # continua -> KS
        ("deposit_type", lambda s: s.where(s.index % 4 != 0, "Non Refund")),  # categórica -> PSI
    ],
)
def test_each_test_type_detects_its_variable(detector, parts, feature, transform):
    batch = parts["test"].sample(2000, random_state=7).reset_index(drop=True)
    batch[feature] = transform(batch[feature])
    report = detector.check(batch).set_index("feature")
    assert report.loc[feature, "drift"]
