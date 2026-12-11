import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from src.data import context_features, load_series, prepare_series, window_ends
from src.models import BASELINES, LEARNED_MODELS, baseline_scores, build_model
from src.scoring import aggregate_scores, evaluate_scores, fit_thresholds
from src.train import Settings, WindowBatches, _train_mse, _validation, fit, learned_scores, training_batch_size


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def contract(values, train, val, anomalies=(), *, freq="h"):
    t = np.arange(len(values))
    labels = np.isin(t, anomalies)
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-05", periods=len(t), freq=freq),
        "value": values,
        "label": labels.astype(int),
        "anomaly_type": np.where(labels, "Point", "normal"),
        "subtype": np.where(labels, "spike", ""),
        "event_id": np.where(labels, t + 1, 0),
        "split": np.where(t < train, "train", np.where(t < val, "val", "test")),
    })


def test_contract_and_fit_window_boundaries(tmp_path):
    frame = contract(np.arange(40, dtype=float), 16, 28, anomalies=(3, 18))
    frame.loc[[3, 19, 35], "value"] = (1e6, -1e6, 9e6)
    path = tmp_path / "series.csv"
    frame.to_csv(path, index=False)
    series = load_series(path)
    normal_train = np.delete(np.arange(16), 3)
    assert series.train_mean == pytest.approx(normal_train.mean())
    assert series.train_std == pytest.approx(normal_train.std())
    np.testing.assert_array_equal(
        window_ends(series, 3, reconstruction=False, fit_split="train"),
        np.arange(7, 16),
    )
    np.testing.assert_array_equal(
        window_ends(series, 3, reconstruction=True, fit_split="val"),
        np.r_[16:18, 19:28],
    )
    np.testing.assert_array_equal(window_ends(series, 3, reconstruction=False), np.arange(3, 40))
    assert series.frame.loc[0, "subtype"] == ""
    with pytest.raises(ValueError, match="strictly increasing"):
        prepare_series(frame.iloc[::-1])


def test_context_exact_timestamp_and_missing_masks():
    frame = contract(np.arange(24 * 9, dtype=float), 24, 24 * 8, anomalies=(3,))
    frame = frame.drop(index=30).reset_index(drop=True)
    series = prepare_series(frame)
    full = context_features(series, "full")
    assert full.shape == (len(frame), 8)
    np.testing.assert_array_equal(full[:, :4], context_features(series, "calendar"))
    np.testing.assert_array_equal(full[:, 4:], context_features(series, "lags"))
    # Tuesday 03:00 sees Monday 03:00. Missing Tuesday 06:00 cannot fill Wednesday's lag.
    np.testing.assert_allclose(full[27, 4:], [series.values[3], 1, 0, 0])
    np.testing.assert_array_equal(full[53, 4:], [0, 0, 0, 0])
    np.testing.assert_array_equal(context_features(series, "lags", fitting=True)[27], np.zeros(4))
    np.testing.assert_allclose(full[170, 6:], [series.values[3], 1])
    np.testing.assert_allclose(full[0, :4], [0, 1, 0, 1], atol=1e-7)


@pytest.mark.parametrize("name", LEARNED_MODELS)
def test_small_batch_memorization(name):
    tile = np.array([-0.8, 0.25, 1.2, 0.4, -0.5, 0.7, -0.2, 0.3])
    # Keep the boundary continuous so the first val windows repeat the training pattern.
    frame = contract(np.tile(tile, 8), 24, 48, freq="s")
    series = prepare_series(frame)
    settings = Settings(window=12, hidden=32, batch_size=16, epochs=320, patience=320,
                        learning_rate=0.015, seed=9)
    result = fit(series, name, settings)
    assert result.train_windows in (12, 13)
    assert result.best_validation["val_loss"] < 0.008
    assert result.best_validation["val_loss"] < result.history[0]["val_loss"] * 0.02


@pytest.mark.parametrize("name", LEARNED_MODELS)
def test_seeded_untrained_scores_and_future_invariance(name):
    t = np.arange(250)
    frame = contract(np.sin(t / 13), 60, 170)
    series = prepare_series(frame)
    settings = Settings(window=7, hidden=8, seed=4, latent=4)
    fit_a = fit(series, name, settings, untrained=True)
    fit_b = fit(series, name, settings, untrained=True)
    assert fit_a.history == [] and fit_a.stop_reason == "untrained"
    raw = learned_scores(fit_a.model, series, name, settings)
    assert np.isfinite(raw[60:]).all()
    np.testing.assert_array_equal(raw, learned_scores(fit_b.model, series, name, settings))
    rng = np.random.default_rng(42)
    frame.loc[201:, "value"] = rng.normal(100, 20, len(frame) - 201)
    after = prepare_series(frame)
    updated = learned_scores(fit_a.model, after, name, settings)
    np.testing.assert_array_equal(raw[:201], updated[:201])
    np.testing.assert_array_equal(
        aggregate_scores(raw, 8).iloc[:201], aggregate_scores(updated, 8).iloc[:201],
    )
    assert not np.array_equal(raw[201:], updated[201:])


class LastValue(nn.Module):
    def forward(self, inputs, context=None):
        return inputs[:, -1]


class LastErrorOnly(nn.Module):
    def forward(self, inputs, context=None):
        return inputs.squeeze(-1) + torch.tensor([100.0, 100.0, 0.5], device=inputs.device)


def test_endpoint_and_reconstruction_last_coordinate():
    series = prepare_series(contract(np.arange(16), 8, 12))
    settings = Settings(window=3, batch_size=2)
    prediction = learned_scores(LastValue(), series, "mlp", settings)
    reconstruction = learned_scores(LastErrorOnly(), series, "mlp_ae", settings)
    assert np.isnan(prediction[:8]).all()
    expected = np.square(np.diff(series.values))[7:]
    np.testing.assert_allclose(prediction[8:], expected)
    np.testing.assert_allclose(reconstruction[8:], 0.25, atol=3e-7)


@pytest.mark.parametrize("name, reconstruction", [("mlp", False), ("mlp_ae", True)])
def test_short_validation_accepts_train_history_and_anomalous_inputs(name, reconstruction):
    series = prepare_series(contract(np.arange(95), 70, 77, anomalies=(3, 68, 72, 74)))
    expected_val = np.array([70, 71, 73, 75, 76])
    np.testing.assert_array_equal(
        window_ends(series, 48, reconstruction=reconstruction, fit_split="val"), expected_val,
    )
    np.testing.assert_array_equal(
        window_ends(series, 48, reconstruction=reconstruction, fit_split="train"),
        np.arange(52 - int(reconstruction), 68),
    )
    result = fit(series, name, Settings(window=48, epochs=1))
    assert result.val_windows == len(expected_val)
    assert np.isfinite(result.best_validation["val_loss"])


@pytest.mark.parametrize("name, reconstruction", [("context_lstm", False), ("mlp_ae", True)])
@pytest.mark.parametrize("mask_history", [False, True])
def test_validation_endpoints_and_inputs_are_causal(name, reconstruction, mask_history):
    frame = contract(np.arange(90), 60, 75, anomalies=(38, 61, 73))
    settings = Settings(window=6)
    before = prepare_series(frame)
    frame.loc[63:, "value"] += 1000
    frame.loc[63:, "label"] = 1
    frame.loc[63:, "anomaly_type"] = "Point"
    frame.loc[63:, "event_id"] = np.arange(64, len(frame) + 1)
    after = prepare_series(frame)
    gathered = []
    for series in (before, after):
        ends = window_ends(series, 6, reconstruction=reconstruction, fit_split="val")
        ends = torch.as_tensor(ends[ends <= 62])
        assert ends.tolist() == [60, 62]
        batches = WindowBatches(series, name, settings, fitting=mask_history, mask_values=mask_history)
        inputs, targets, context = batches.batch(ends)
        last = 62 if reconstruction else 61
        positions = np.arange(last - 5, last + 1)
        expected = series.values[positions].copy()
        if mask_history:
            expected[positions == 61] = 0
        np.testing.assert_array_equal(inputs[-1, :, 0], expected)
        assert targets[-1, -1].item() == series.values[62]
        if context is not None:
            np.testing.assert_array_equal(
                context[-1, 4:6], [0, 0] if mask_history else [series.values[38], 1],
            )
        gathered.append((inputs, targets) if context is None else (inputs, targets, context))
    for old, new in zip(*gathered):
        torch.testing.assert_close(old, new, rtol=0, atol=0)


def test_reconstruction_validation_masks_anomalous_target_coordinates_only():
    series = prepare_series(contract(np.arange(16), 8, 13, anomalies=(7, 9)))
    settings = Settings(window=3, batch_size=2)
    ends = window_ends(series, 3, reconstruction=True, fit_split="val")
    batches = WindowBatches(series, "mlp_ae", settings, fitting=False)
    inputs, _, _ = batches.batch(torch.as_tensor(ends))
    assert inputs[0, 1, 0].item() == series.values[7]
    validation = _validation(LastErrorOnly(), batches, torch.as_tensor(ends), settings.batch_size)
    assert validation["val_point_mse"] == pytest.approx(0.25, abs=3e-7)
    assert validation["val_loss"] == pytest.approx((5 * 100**2 + 4 * 0.25) / 9)


def test_calendar_scale_uses_normal_training_slot_then_pooled_residual():
    times = pd.DatetimeIndex([pd.Timestamp("2026-01-05") + pd.Timedelta(days=day, hours=hour)
                             for day in range(15) for hour in range(3)])
    values = np.r_[np.zeros(21), np.tile([4, 0, 8], 7), [8, 6, 0]]
    values[4] = 100
    frame = contract(values, 42, 42, anomalies=(4,))
    frame["timestamp"] = times
    raw = baseline_scores("calendar_median", prepare_series(frame), 4)
    np.testing.assert_allclose(raw[-3:], [6 / (2 * 1.4826), 6 / (2 * 1.4826), 1 / 1.4826], rtol=1e-6)


@pytest.mark.parametrize("name", ["mlp_ae", "lstm_ae"])
def test_reconstruction_requires_window_larger_than_latent(name):
    with pytest.raises(ValueError, match="must exceed positive latent size"):
        build_model(name, 8, 32)


@pytest.mark.parametrize("name", BASELINES)
def test_baselines_ignore_future_validation_and_test_observations(name):
    values = np.cos(np.arange(240) / 9)
    frame = contract(values, 120, 160, anomalies=(132, 204))
    before = baseline_scores(name, prepare_series(frame), 6)
    frame.loc[146:, "value"] += 10
    after = baseline_scores(name, prepare_series(frame), 6)
    np.testing.assert_array_equal(before[120:146], after[120:146])
    assert np.isnan(before[:120]).all()
    assert np.isfinite(before[120:]).all()


def test_thresholds_and_official_metrics_use_aligned_test_suffix():
    series = prepare_series(contract(np.arange(18), 4, 10, anomalies=(6, 11, 12)))
    raw = [np.nan] * 4 + [0.1, 0.2, 100.0, 0.4, 0.7, 0.8, 0.0, 1.0, 0.95, 0.0, 0.0, 0.8, 0.15, 0.0]
    scores = aggregate_scores(raw, 2)
    thresholds = fit_thresholds(scores, series, post_window=0, min_points=1)
    assert thresholds["point"] == pytest.approx(np.quantile([0.1, 0.2, 0.4, 0.7, 0.8], 0.99))
    assert scores.loc[5, "window_mean"] == pytest.approx(0.15)
    assert scores.loc[5, "ewma"] == pytest.approx(1 / 6)
    report = evaluate_scores(scores, series, thresholds, vus_window=2)["point"]
    assert report["PR-AUC"] == report["Recall"] == report["Event Recall"] == 1.0
    assert report["Precision"] == pytest.approx(2 / 3)
    assert report["F1"] == pytest.approx(0.8)
    assert report["FPR"] == pytest.approx(1 / 6)
    assert 0 <= report["VUS-PR"] <= 1
    assert report["scored_test_rows"] == report["total_test_rows"] == 8


def test_fit_cap_early_stopping_restores_best_state():
    series = prepare_series(contract(np.sin(np.arange(120) / 5), 50, 100))
    settings = Settings(window=5, epochs=15, patience=2, batch_size=8, train_cap=16, learning_rate=0.3)
    first = fit(series, "mlp", settings)
    repeat = fit(series, "mlp", replace(settings, epochs=first.best_epoch))
    assert first.train_windows == 16
    assert first.val_windows == 50
    assert first.stop_reason == "early_stopping"
    assert first.best_epoch < len(first.history)
    np.testing.assert_array_equal(
        learned_scores(first.model, series, "mlp", settings),
        learned_scores(repeat.model, series, "mlp", settings),
    )


@pytest.mark.parametrize(("windows", "batch"), [(15, 16), (319, 16), (321, 17), (721, 37), (2560, 128), (5000, 128)])
def test_training_batch_size_tracks_sampled_train_windows(windows, batch):
    assert training_batch_size(windows) == batch


def test_train_loss_diagnostics_compare_same_windows_and_best_checkpoint():
    series = prepare_series(contract(np.sin(np.arange(600) / 8), 390, 480))
    settings = Settings(window=8, epochs=4, seed=7, dropout=0.1)
    trained = fit(series, "mlp_ae", replace(settings, latent=4), measure_initial=True)
    control = fit(series, "mlp_ae", replace(settings, latent=4), untrained=True, measure_initial=True)
    assert trained.train_batch_size == control.train_batch_size == 20
    assert trained.updates_per_epoch == control.updates_per_epoch == 20
    assert trained.initial_train_loss == control.initial_train_loss
    assert trained.initial_val_loss == control.initial_val_loss
    train = WindowBatches(series, "mlp_ae", settings, fitting=True)
    ends = torch.as_tensor(window_ends(series, 8, reconstruction=True, fit_split="train"))
    assert trained.best_train_loss == _train_mse(trained.model, train, ends, settings.batch_size)
    assert trained.best_train_loss < trained.initial_train_loss
    assert control.best_train_loss is None


def test_cli_writes_scores_and_thresholds_without_checkpoint(tmp_path):
    root = Path(__file__).resolve().parents[1]
    frame = contract(np.sin(np.arange(160) / 7), 80, 120, anomalies=(130, 131))
    source, output = tmp_path / "series.csv", tmp_path / "result" / "scores.csv"
    frame.to_csv(source, index=False)
    subprocess.run(
        [sys.executable, "-I", "-B", str(root / "src/train.py"), str(source),
         "--model", "context_lstm", "--window", "8", "--context", "lags",
         "--untrained", "--metrics", "--vus-window", "2", "--output", str(output)],
        cwd=tmp_path,
        check=True,
    )
    actual = pd.read_csv(output)
    metadata = json.loads(output.with_suffix(".json").read_text())
    assert list(actual.columns[-3:]) == ["point", "window_mean", "ewma"]
    np.testing.assert_array_equal(
        pd.to_datetime(actual.timestamp, utc=True), pd.to_datetime(frame.timestamp, utc=True),
    )
    assert len(actual) == len(frame)
    assert set(metadata["thresholds"]) == set(metadata["metrics"]) == set(actual.columns[-3:])
    assert metadata["stop_reason"] == "untrained"
    assert sorted(path.name for path in output.parent.iterdir()) == ["scores.csv", "scores.json"]
