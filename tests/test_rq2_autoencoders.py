from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import hc_measure
from scripts.evaluate import aligned_raw, evaluation_tasks
from scripts.rq2_hc_diagnose import amplitude_points, restore_amplitude
from src.data import prepare_series
from src.models import baseline_scores, build_model
from src.rq2_models import CALENDAR_SEGMENT_STATISTICS, RQ2_AUTOENCODERS
from src.rq2_train import CalendarWindowBatches, autoencoder_input, calendar_residuals, score_autoencoder
from src.run import run, window_steps
from src.train import Settings
from test_detectors import contract
from test_experiment import make_dataset


def test_calendar_residuals_use_signed_normal_train_only_and_sparse_cell_fallback():
    values = np.arange(29, dtype=float)
    values[:15:7] = [70, 80, 90]
    values[21:23] = [10, 20]
    frame = contract(values, 15, 21, freq="D")
    series = prepare_series(frame)
    residual = calendar_residuals(series).values
    center_fallback = np.median(values[:15])
    expected = np.full(15, center_fallback)
    expected[::7] = 80
    scale = 1.4826 * np.median(np.abs(values[:15] - expected))
    assert residual[21] == pytest.approx((10 - 80) / scale)
    assert residual[22] == pytest.approx((20 - center_fallback) / scale)
    frame.loc[23:, "value"] = 1e6
    np.testing.assert_array_equal(residual[:23], calendar_residuals(prepare_series(frame)).values[:23])


def test_time_condition_is_aligned_and_decoder_receives_all_four_calendar_features():
    series = prepare_series(contract(np.arange(64), 24, 48))
    settings = Settings(window=12, latent=4)
    windows = CalendarWindowBatches(series, settings)
    inputs, target, context = windows.batch(torch.tensor([24]))
    torch.testing.assert_close(target, inputs.squeeze(-1))
    torch.testing.assert_close(context[0, -1], torch.tensor([0, 1, np.sin(2 * np.pi / 7),
                                                           np.cos(2 * np.pi / 7)], dtype=torch.float32))
    model = build_model("ae_timecond", 12, 32, latent=4).eval()
    captured = []
    handle = model.decoder.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    assert model(inputs, context).shape == target.shape
    handle.remove()
    torch.testing.assert_close(captured[0][..., -4:], context)


def test_calendar_ablation_keeps_the_original_zero_for_scale_only():
    values = np.array([10, 40, 12, 44, 14, 48, 16, 52, 20, 60, 17, 63], dtype=float)
    series = prepare_series(contract(values, 8, 10, freq="12h"))
    np.testing.assert_allclose(autoencoder_input(series, "ae_calcenter").values[-2:],
                               [4 / series.train_std, 17 / series.train_std], rtol=1e-6)
    slot_scale = 1.4826 * np.array([2, 4])
    np.testing.assert_allclose(autoencoder_input(series, "ae_calscale").values[-2:],
                               values[-2:] / slot_scale, rtol=1e-6)
    np.testing.assert_allclose(calendar_residuals(series).values[-2:], [4, 17] / slot_scale, rtol=1e-6)


@pytest.mark.parametrize("name", ["ae_calres_win", "ae_calres_tc_win"])
def test_window_error_uses_the_mean_and_is_stamped_at_the_current_endpoint(name):
    class ZeroDecoder(torch.nn.Module):
        def forward(self, inputs, context):
            if name == "ae_calres_tc_win":
                assert context.shape == (*inputs.shape[:2], 4)
            else:
                assert context is None
            return torch.zeros_like(inputs.squeeze(-1))

    values = np.arange(32, dtype=float) ** 2
    series = prepare_series(contract(values, 12, 20))
    settings = Settings(window=5, latent=2)
    transformed = calendar_residuals(series).values
    score = score_autoencoder(ZeroDecoder(), series, name, settings)
    assert np.isnan(score[:12]).all()
    expected = [np.square(transformed[end - 4:end + 1]).mean() for end in range(12, len(values))]
    np.testing.assert_allclose(score[12:], expected, rtol=1e-6)


def test_memory_addresses_a_sparse_normalized_mixture_and_receives_gradients():
    torch.manual_seed(22)
    model = build_model("ae_memory", 12, 8, latent=4)
    inputs = torch.randn(3, 12, 1)
    prediction, weights = model.reconstruct(inputs)
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(3))
    assert (weights == 0).any(dim=1).all()
    entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1).mean()
    ((prediction - inputs.squeeze(-1)).square().mean() + .0002 * entropy).backward()
    assert torch.isfinite(model.memory.grad).all() and (model.memory.grad != 0).any()
    uniform = model.attention(torch.zeros(1, 4))
    assert uniform.sum() == 1 and uniform.count_nonzero() == 1


def test_denoising_changes_encoder_input_only_in_training_mode():
    model = build_model("ae_denoise", 12, 8, latent=4)
    values = torch.zeros(2, 12, 1)
    captured = []
    handle = model.encoder.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    model(values)
    model.eval()(values)
    handle.remove()
    assert values.count_nonzero() == 0
    assert captured[0].count_nonzero() > 0
    torch.testing.assert_close(captured[1], values)


def test_rq2_variants_register_fit_and_score_both_weight_conditions(tmp_path):
    folder = make_dataset(tmp_path)
    models = [*RQ2_AUTOENCODERS, CALENDAR_SEGMENT_STATISTICS]
    config = hc_measure.fit_config(folder.name, models, (0,))
    config["devices"] = dict(cpu_workers=2, cpu_fallback_workers=2, mps_workers=0)
    config["training"] = {**config["training"], "epochs": 1}
    output = tmp_path / "results"
    assert run(config, tmp_path, output) == 0
    tasks = evaluation_tasks(config, tmp_path, output)
    assert len(tasks) == 2 * len(RQ2_AUTOENCODERS) + 1
    assert CALENDAR_SEGMENT_STATISTICS not in hc_measure.BASELINES
    series = prepare_series(pd.read_csv(folder / "series/a.csv", keep_default_na=False))
    for _, name, horizons, latent, seeds, *_ in tasks:
        horizon = "24h" if name.removesuffix("_untrained") == "ae_calres_long" else "12h"
        if name == CALENDAR_SEGMENT_STATISTICS:
            assert (horizons, latent) == (["2h"], None)
        else:
            assert (horizons, latent) == ([horizon], 8)
        assert seeds == [0]
        window = window_steps(horizons[0], 60)
        partition = output / "scores" / folder.name / name / f"w{window}/seed0.parquet"
        frame = pd.read_parquet(partition)
        scores = aligned_raw(frame[frame.series_id.eq("a")], folder.name, "a", series)
        assert np.isnan(scores[:90]).all() and np.isfinite(scores[90:]).all()
        if name == CALENDAR_SEGMENT_STATISTICS:
            expected = baseline_scores("segment_statistics", calendar_residuals(series), window)
            np.testing.assert_array_equal(scores, expected)
    assert window_steps(hc_measure.HORIZONS["ae_calres_long"], 5) == 96


def test_amplitude_control_restores_only_amplitude_points_and_compares_same_rows():
    clean = contract(np.arange(20, dtype=float), 8, 12)
    factual = clean.copy()
    factual.loc[14:16, ["value", "label", "anomaly_type", "subtype", "event_id"]] = (
        0.0, 1, "Collective", "amplitude_reduction", 1,
    )
    factual.loc[18, ["value", "label", "anomaly_type", "subtype", "event_id"]] = (99, 1, "Point", "spike", 2)
    series = prepare_series(factual)
    source = SimpleNamespace(name="fixture", origin="fixture", minutes=60,
                             frame=prepare_series(clean).frame)
    events = [SimpleNamespace(event_id="1", start=14, stop=17)]
    control = restore_amplitude(series, source, {"origin": "fixture", "interval_minutes": 60}, events)
    np.testing.assert_array_equal(control.frame.value.iloc[14:17], [14, 15, 16])
    assert control.frame.value.iat[18] == 99
    pairs = amplitude_points(series.frame.value.to_numpy(), control.frame.value.to_numpy(), events, history=2)
    assert pairs["lower"].tolist() == [True, True, True]
    assert pairs["full_current_event_window"].tolist() == [False, False, True]
