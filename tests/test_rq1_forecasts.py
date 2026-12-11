import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from scripts import hc_measure
from scripts.evaluate import aligned_raw, evaluation_tasks
from src import rq1_models
from src.data import prepare_series
from src.rq1_models import (RQ1_VARIANTS, build_rq1_predictor, fit_rq1, score_rq1,
                            student_nll, variant_loss, variant_score)
from src.run import run
from src.train import Settings, WindowBatches
from test_detectors import contract
from test_experiment import make_dataset


def test_gaussian_contexts_use_original_observations_and_the_requested_features():
    series = prepare_series(contract(np.arange(270, dtype=float) ** 2, 190, 225))
    ends = torch.tensor([220])
    for name, size in [("ctx_lstm_gauss", 8), ("ctx_lstm_cal_gauss", 4)]:
        variant = RQ1_VARIANTS[name]
        settings = Settings(window=24, context=variant.context)
        windows = WindowBatches(series, variant.base, settings, fitting=False)
        inputs, target, context = windows.batch(ends)
        torch.testing.assert_close(inputs[0, :, 0], torch.tensor(series.values[196:220]))
        assert context.shape == (1, size)
        if size == 8:
            assert context[0, 4:].tolist() == pytest.approx([series.values[196], 1, series.values[52], 1])
        mean, variance = build_rq1_predictor(variant, settings)(inputs, context)
        torch.testing.assert_close(variant_score((mean, variance), target, "gaussian"),
                                   (target - mean).abs() / variance.sqrt())


def test_student_degrees_density_and_scale():
    variant = RQ1_VARIANTS["lstm_student"]
    model = build_rq1_predictor(variant, Settings())
    targets = torch.tensor([[1.2], [-2.4], [0.8]])
    prediction = model(torch.zeros(3, 7, 1))
    mean, scale, degrees = prediction
    standardized = (targets - mean) / scale
    assert degrees.item() == pytest.approx(5.0)
    torch.testing.assert_close(student_nll(standardized, degrees),
                               -torch.distributions.StudentT(degrees).log_prob(standardized))
    loss = variant_loss(prediction, targets, "student")
    torch.testing.assert_close(loss, -torch.distributions.StudentT(degrees, mean, scale).log_prob(targets).mean())
    loss.backward()
    assert model.raw_degrees.grad.abs() > 0
    with torch.no_grad():
        model.raw_degrees.fill_(-50)
        assert model(torch.zeros(1, 7, 1))[2].item() == pytest.approx(2.1)


def test_ensemble_uses_three_initializations_and_scores_the_mean_prediction():
    series = prepare_series(contract(np.arange(100), 40, 70))
    settings = Settings(window=12, seed=2)
    result = fit_rq1(series, "ctx_lstm_ens", settings, untrained=True)
    assert [item["seed"] for item in result.member_fits] == [2, 102, 202]
    assert not torch.equal(result.model[0].head.weight, result.model[1].head.weight)

    class Constant(nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value

        def forward(self, inputs, context):
            return inputs.new_full((len(inputs), 1), self.value)

    models = nn.ModuleList([Constant(-2), Constant(0), Constant(2)])
    scores = score_rq1(models, series, "ctx_lstm_ens", settings)
    assert np.isnan(scores[:40]).all()
    np.testing.assert_allclose(scores[40:], np.abs(series.values[40:]))


def test_ensemble_keeps_the_training_samples_and_rng_stream_fixed(monkeypatch):
    first_training_batch = []

    def capture(variant, settings):
        model = build_rq1_predictor(variant, settings)
        seen = []
        first_training_batch.append(seen)

        def track(module, inputs):
            if module.training and not seen:
                seen.extend([inputs[0].detach().clone(), torch.rand(4)])

        model.register_forward_pre_hook(track)
        return model

    monkeypatch.setattr(rq1_models, "build_rq1_predictor", capture)
    series = prepare_series(contract(np.arange(110), 50, 80))
    fit_rq1(series, "ctx_lstm_ens", Settings(window=8, epochs=1, layers=2, dropout=.1, train_cap=22, seed=1))
    assert len(first_training_batch) == 3
    for inputs, random_draws in first_training_batch[1:]:
        torch.testing.assert_close(inputs, first_training_batch[0][0])
        torch.testing.assert_close(random_draws, first_training_batch[0][1])


def test_rq1_models_are_registered_for_fitting_and_both_score_conditions(tmp_path):
    folder = make_dataset(tmp_path)
    config = hc_measure.fit_config(folder.name, RQ1_VARIANTS, (0,))
    config["devices"] = dict(cpu_workers=2, cpu_fallback_workers=2, mps_workers=0)
    config["training"] = {**config["training"], "epochs": 1}
    output = tmp_path / "out"
    assert run(config, tmp_path, output) == 0
    tasks = evaluation_tasks(config, tmp_path, output)
    assert len(tasks) == 2 * len(RQ1_VARIANTS)
    series = prepare_series(pd.read_csv(folder / "series/a.csv", keep_default_na=False))
    for _, name, horizon, latent, seeds, *_ in tasks:
        assert (horizon, latent, seeds) == (["24h"], None, [0])
        frame = pd.read_parquet(output / "scores" / folder.name / name / "w24/seed0.parquet")
        scores = aligned_raw(frame[frame.series_id.eq("a")], folder.name, "a", series)
        assert np.isnan(scores[:90]).all() and np.isfinite(scores[90:]).all()
