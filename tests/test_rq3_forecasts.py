import numpy as np
import pandas as pd
import pytest
import torch

from scripts import hc_measure
from scripts.evaluate import evaluation_tasks
from src.data import context_features, prepare_series
from src.rq2_train import calendar_residuals
from src.rq3_models import (FORECAST_VARIANTS, build_forecast, contrastive_loss, contrastive_views,
                            forecast_error, forecast_loss)
from src.rq3_train import fit_forecast, forecast_windows, score_forecast, training_batch, training_ends
from src.run import run
from src.train import Settings
from test_detectors import contract
from test_experiment import make_dataset


def test_calendar_forecast_uses_only_previous_residuals_and_known_target_calendar():
    t = np.arange(280)
    frame = contract(np.sin(t / 4) + t * 0.01, 180, 220)
    series = prepare_series(frame)
    variant = FORECAST_VARIANTS["ctx_calres"]
    settings = Settings(window=24)
    end = torch.tensor([230])
    inputs, target, calendar = forecast_windows(series, variant, settings).batch(end)
    residuals = calendar_residuals(series).values
    features = context_features(series, "calendar")
    assert inputs.shape == (1, 24, 5)
    np.testing.assert_array_equal(inputs[0, :, 0], residuals[206:230])
    np.testing.assert_array_equal(inputs[0, :, 1:], features[206:230])
    np.testing.assert_array_equal(calendar[0], features[230])
    assert target.item() == residuals[230]

    frame.loc[230:, "value"] += 1000
    changed = prepare_series(frame)
    future_inputs, future_target, future_calendar = forecast_windows(changed, variant, settings).batch(end)
    torch.testing.assert_close(inputs, future_inputs)
    torch.testing.assert_close(calendar, future_calendar)
    assert target.item() != future_target.item()


def test_gaussian_and_mse_lstm_start_with_equal_mean_forecasts():
    settings = Settings(window=8, hidden=32, layers=2, context="calendar", dropout=0.1)
    inputs = torch.randn(2, 8, 5)
    calendar = torch.randn(2, 4)
    torch.manual_seed(2)
    gaussian = build_forecast("ctx_calres", settings).eval()
    torch.manual_seed(2)
    mse = build_forecast("ctx_calres_mse", settings).eval()
    with torch.inference_mode():
        mean, variance = gaussian(inputs, calendar)
        torch.testing.assert_close(mean, mse(inputs, calendar))
    assert torch.all(variance > 0)


def test_transformer_attention_cannot_read_later_history_tokens():
    model = build_forecast("ctx_transformer", Settings(window=8, hidden=32, layers=2)).eval()
    inputs = torch.randn(2, 8, 5)
    changed = inputs.clone()
    changed[:, 5:] += 10
    with torch.inference_mode():
        original, perturbed = model.encode(inputs), model.encode(changed)
    torch.testing.assert_close(original[:, :5], perturbed[:, :5])
    assert not torch.allclose(original[:, 5:], perturbed[:, 5:])


def test_forecast_objectives_and_anomaly_scores():
    target = torch.tensor([[4.0]])
    mean = torch.tensor([[0.0]])
    variance = torch.tensor([[4.0]])
    assert forecast_loss((mean, variance), target, "gaussian").item() == pytest.approx((np.log(4) + 4) / 2)
    assert forecast_error((mean, variance), target, "gaussian").item() == 2.0
    assert forecast_loss(mean, target, "huber").item() == 3.5
    assert forecast_error(mean, target, "huber").item() == 16.0
    assert forecast_error(mean, target, "mse").item() == 4.0


def test_dropmed_changes_only_history_residual_channel():
    series = prepare_series(contract(100 + np.sin(np.arange(280) / 4), 180, 220))
    settings = Settings(window=24)
    end = torch.tensor([230])
    centered = forecast_windows(series, FORECAST_VARIANTS["ctx_calres_mse"], settings).batch(end)
    scale_only = forecast_windows(series, FORECAST_VARIANTS["ctx_calres_mse_dropmed"], settings).batch(end)
    np.testing.assert_array_equal(scale_only[0][0, :, 0], calendar_residuals(series, center=False).values[206:230])
    assert not torch.equal(centered[0][..., 0], scale_only[0][..., 0])
    torch.testing.assert_close(centered[0][..., 1:], scale_only[0][..., 1:])
    torch.testing.assert_close(centered[1], scale_only[1])
    torch.testing.assert_close(centered[2], scale_only[2])


def test_transformer_mse_preserves_seeded_gaussian_mean():
    settings = Settings(window=8, hidden=32, layers=2)
    inputs, calendar = torch.randn(2, 8, 5), torch.randn(2, 4)
    torch.manual_seed(7)
    gaussian = build_forecast("ctx_transformer", settings).eval()
    torch.manual_seed(7)
    mse = build_forecast("ctx_tf_mse", settings).eval()
    with torch.inference_mode():
        torch.testing.assert_close(gaussian(inputs, calendar)[0], mse(inputs, calendar))


def test_contrastive_views_change_values_but_preserve_calendar_and_backpropagate():
    inputs = torch.ones(4, 8, 5)
    noisy, scaled = contrastive_views(inputs, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(noisy[..., 1:], inputs[..., 1:])
    torch.testing.assert_close(scaled[..., 1:], inputs[..., 1:])
    assert not torch.equal(noisy[..., 0], inputs[..., 0])
    assert ((scaled[..., 0] >= 0.9) & (scaled[..., 0] <= 1.1)).all()
    torch.testing.assert_close(scaled[..., 0], scaled[:, :1, 0].expand(-1, 8))
    encoder = torch.nn.LSTM(5, 8, batch_first=True)
    loss = contrastive_loss(encoder, noisy)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert torch.isfinite(encoder.weight_ih_l0.grad).all()


def test_headonly_uses_same_pretraining_as_finetune_and_untrained_skips_it():
    series = prepare_series(contract(np.sin(np.arange(128)), 68, 103))
    settings = Settings(window=8, hidden=8, epochs=1, layers=2)
    full = fit_forecast(series, "ctx_ssl", settings)
    frozen = fit_forecast(series, "ctx_ssl_headonly", settings)
    control = fit_forecast(series, "ctx_ssl", settings, untrained=True)
    assert full.pretraining == frozen.pretraining
    assert all(not param.requires_grad for param in frozen.model.rnn.parameters())
    assert all(param.requires_grad for param in full.model.rnn.parameters())
    assert not hasattr(control, "pretraining") and not control.history
    assert any(not torch.equal(a, b) for a, b in zip(frozen.model.rnn.parameters(), control.model.rnn.parameters()))


def test_multi_horizon_targets_stay_in_split_and_scoring_uses_first_output_only():
    series = prepare_series(contract(100 + np.sin(np.arange(128)), 68, 103, anomalies=(93,)))
    settings = Settings(window=8, hidden=8)
    for split in ("train", "val"):
        ends = training_ends(series, settings.window, 4, split)
        assert (series.splits[ends[:, None] + np.arange(4)] == split).all()
        assert (series.labels[ends[:, None] + np.arange(4)] == 0).all()
    variant = FORECAST_VARIANTS["ctx_calres_mse_mh"]
    windows = forecast_windows(series, variant, settings)
    _, targets, _ = training_batch(windows, torch.tensor([105]), 4)
    np.testing.assert_array_equal(targets[0], calendar_residuals(series).values[105:109])
    model = build_forecast("ctx_calres_mse_mh", settings).eval()
    initial = score_forecast(model, series, "ctx_calres_mse_mh", settings)
    with torch.no_grad():
        model.head.bias[1:] += 1000
    changed = score_forecast(model, series, "ctx_calres_mse_mh", settings)
    np.testing.assert_array_equal(initial, changed)
    assert np.isfinite(changed[-1])


def test_ensemble_averages_seeded_predictions_before_scoring():
    series = prepare_series(contract(np.sin(np.arange(128)), 68, 103))
    settings = Settings(window=8, hidden=8, seed=2)
    fit = fit_forecast(series, "ctx_calres_mse_ens", settings, untrained=True)
    inputs, target, calendar = forecast_windows(
        series, FORECAST_VARIANTS["ctx_calres_mse_ens"], settings,
    ).batch(torch.tensor([105]))
    members = []
    for seed in (2, 102, 202):
        torch.manual_seed(seed)
        members.append(build_forecast("ctx_calres_mse", settings).eval())
    with torch.inference_mode():
        expected = (torch.stack([model(inputs, calendar) for model in members]).mean() - target).abs().item()
    actual = score_forecast(fit.model, series, "ctx_calres_mse_ens", settings)[105]
    assert actual == pytest.approx(expected)
    assert [member["init_seed"] for member in fit.member_fits] == [2, 102, 202]


def test_first_trained_ensemble_member_matches_standalone_at_same_seed():
    series = prepare_series(contract(np.sin(np.arange(128)), 68, 103))
    settings = Settings(window=8, hidden=8, seed=2, epochs=1, layers=2, dropout=0.1)
    first = fit_forecast(series, "ctx_calres_mse_ens", settings).model.members[0]
    base = fit_forecast(series, "ctx_calres_mse", settings).model
    for member_weight, single_weight in zip(first.parameters(), base.parameters(), strict=True):
        torch.testing.assert_close(member_weight, single_weight, rtol=0, atol=0)


def test_registered_forecasts_fit_and_score_with_and_without_training(tmp_path):
    folder = make_dataset(tmp_path)
    config = hc_measure.fit_config(folder.name, FORECAST_VARIANTS, (0,))
    config["devices"] = dict(cpu_workers=2, cpu_fallback_workers=2, mps_workers=0)
    config["training"] = {**config["training"], "epochs": 1}
    output = tmp_path / "results"
    assert run(config, tmp_path, output) == 0
    tasks = evaluation_tasks(config, tmp_path, output)
    assert len(tasks) == 2 * len(FORECAST_VARIANTS)
    for _, name, horizons, latent, seeds, *_ in tasks:
        assert (horizons, latent, seeds) == (["24h"], None, [0])
        path = output / "scores" / folder.name / name / "w24/seed0.parquet"
        frame = pd.read_parquet(path).loc[lambda rows: rows.series_id.eq("a")]
        assert np.isnan(frame.raw.iloc[:90]).all()
        assert np.isfinite(frame.raw.iloc[90:]).all()
