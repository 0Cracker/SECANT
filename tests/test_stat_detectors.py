import numpy as np
import pandas as pd
import pytest

from scripts import stat_compare as lead, stat_compare_verify as independent
from src.data import prepare_series
from src.run import window_steps


TRAIN_END = 144
VAL_END = 192
LENGTH = 264
PERIOD = 24
INTERVAL_MINUTES = 60
HORIZON = "2h"


def make_series(values):
    positions = np.arange(len(values))
    splits = np.where(positions < TRAIN_END, "train", np.where(positions < VAL_END, "val", "test"))
    return prepare_series(pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=len(values), freq="h", tz="UTC"),
        "value": values, "split": splits, "label": 0, "anomaly_type": "normal",
        "event_id": 0, "subtype": "",
    }))


def lead_score(model, series):
    entry = {"period_daily": PERIOD, "interval_minutes": INTERVAL_MINUTES}
    _, scores = lead.detector_score(model, entry, series, HORIZON)
    return scores


def independent_score(model, series):
    window = max(2, window_steps(HORIZON, INTERVAL_MINUTES))
    return independent.detector_score(
        model, series.frame["value"].to_numpy(), series.splits, series.labels, window, PERIOD,
    )


@pytest.fixture(params=(lead_score, independent_score), ids=("lead", "independent"))
def implementation(request):
    return request.param


@pytest.fixture(params=independent.DETECTORS)
def detector(request):
    return request.param


@pytest.fixture
def values():
    positions = np.arange(LENGTH)
    noise = np.random.default_rng(41).normal(size=LENGTH)
    return np.sin(2 * np.pi * positions / PERIOD) + 0.003 * positions + 0.25 * noise


@pytest.mark.parametrize("cutoff", (TRAIN_END - 1, TRAIN_END + 12, VAL_END + 23))
def test_future_changes_leave_scores_through_cutoff_unchanged(implementation, detector, values, cutoff):
    changed = values.copy()
    changed[cutoff + 1:] = 30 + 6 * np.arange(LENGTH - cutoff - 1)
    original_scores = implementation(detector, make_series(values))
    changed_scores = implementation(detector, make_series(changed))
    np.testing.assert_array_equal(original_scores[:cutoff + 1], changed_scores[:cutoff + 1])
    assert not np.array_equal(original_scores[cutoff + 1:], changed_scores[cutoff + 1:])


def test_train_scores_are_nan(implementation, detector, values):
    scores = implementation(detector, make_series(values))
    assert np.isnan(scores[:TRAIN_END]).all()
    assert np.isfinite(scores[TRAIN_END:]).all()


@pytest.mark.parametrize("value", (0.0, 0.1))
def test_constant_series_has_finite_scores_after_train(implementation, detector, value):
    scores = implementation(detector, make_series(np.full(LENGTH, value)))
    assert np.isfinite(scores[TRAIN_END:]).all()
