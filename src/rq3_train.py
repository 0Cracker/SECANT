"""Fit and score the forecast variants with the E0 prediction schedule."""

import math
from dataclasses import dataclass, field, replace
from time import perf_counter

import numpy as np
import torch

from .data import window_ends
from .rq2_train import calendar_residuals
from .rq3_models import FORECAST_VARIANTS, MeanForecast, build_forecast, contrastive_loss, forecast_error, forecast_loss
from .train import FitResult, WindowBatches, _synchronize, training_batch_size


@dataclass
class ContrastiveFitResult(FitResult):
    pretraining: dict = field(default_factory=dict)


@dataclass
class EnsembleFitResult(FitResult):
    member_fits: list[dict] = field(default_factory=list)


def forecast_windows(series, variant, settings):
    if variant.calendar:
        residuals = calendar_residuals(series)
        history = calendar_residuals(series, center=False) if variant.scale_only_history else residuals
        windows = WindowBatches(history, "context_lstm", replace(settings, context="calendar"), fitting=False)
        if variant.scale_only_history:
            # Only the history representation changes. The forecast still targets calendar residuals.
            windows.values = torch.as_tensor(residuals.values, device=windows.device)
        return windows
    return WindowBatches(series, "lstm", settings, fitting=False)


def training_ends(series, window, steps, split):
    ends = window_ends(series, window, reconstruction=False, fit_split=split)
    if steps == 1:
        return ends
    ends = ends[ends + steps <= len(series.values)]
    future = ends[:, None] + np.arange(steps)
    return ends[((series.splits[future] == split) & (series.labels[future] == 0)).all(axis=1)]


def training_batch(windows, ends, steps):
    inputs, targets, context = windows.batch(ends)
    if steps > 1:
        future = ends[:, None] + torch.arange(steps, device=ends.device)
        targets = windows.values[future]
    return inputs, targets, context


@torch.inference_mode()
def objective_metrics(model, windows, ends, batch_size, objective, steps=1):
    model.eval()
    total = torch.zeros((), device=windows.device)
    squared = torch.zeros_like(total)
    for batch in ends.split(batch_size):
        inputs, targets, context = training_batch(windows, batch, steps)
        prediction = model(inputs, context)
        total += forecast_loss(prediction, targets, objective) * len(batch)
        mean = prediction[0] if objective == "gaussian" else prediction
        squared += (mean[:, :1] - targets[:, :1]).square().sum()
    return {"val_loss": (total / len(ends)).item(), "val_point_mse": (squared / len(ends)).item()}


@torch.inference_mode()
def contrastive_validation(encoder, windows, ends, batch_size, seed):
    encoder.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    count = 0
    for batch in ends.split(max(2, batch_size)):
        if len(batch) < 2:
            continue
        inputs, _, _ = windows.batch(batch)
        total += contrastive_loss(encoder, inputs, generator=generator).item() * len(batch)
        count += len(batch)
    return total / count


def pretrain_encoder(encoder, windows, train_ends, val_ends, batch_size, settings):
    if min(len(train_ends), len(val_ends)) < 2:
        raise ValueError("contrastive pretraining needs at least two train and validation windows")
    rng = np.random.default_rng(settings.seed)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=settings.learning_rate)
    best_state, best_epoch, best_loss = None, None, float("inf")
    for epoch in range(1, settings.epochs + 1):
        encoder.train()
        shuffled = torch.as_tensor(rng.permutation(train_ends), device=windows.device)
        for ends in shuffled.split(batch_size):
            if len(ends) < 2:
                continue
            inputs, _, _ = windows.batch(ends)
            optimizer.zero_grad(set_to_none=True)
            loss = contrastive_loss(encoder, inputs)
            loss.backward()
            optimizer.step()
        validation = contrastive_validation(encoder, windows, val_ends, settings.batch_size, settings.seed)
        if not math.isfinite(validation):
            raise RuntimeError("non-finite contrastive validation loss")
        if epoch >= settings.min_best_epoch and validation < best_loss:
            best_epoch, best_loss = epoch, validation
            best_state = {key: value.detach().clone() for key, value in encoder.state_dict().items()}
        if best_epoch is not None and epoch - best_epoch >= settings.patience:
            break
    if best_state is None:
        raise RuntimeError("pretraining finished before an eligible checkpoint was reached")
    encoder.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "val_loss": best_loss, "epochs_run": epoch}


def fit_ensemble_forecast(series, settings, *, untrained):
    start = perf_counter()
    seeds = [settings.seed + offset for offset in (0, 100, 200)]
    results = [fit_forecast(series, "ctx_calres_mse", settings, untrained=untrained, init_seed=seed)
               for seed in seeds]
    first = results[0]
    return EnsembleFitResult(
        MeanForecast([result.model for result in results]), [], None, first.train_windows, first.val_windows,
        perf_counter() - start, "untrained" if untrained else "ensemble",
        train_batch_size=first.train_batch_size, updates_per_epoch=first.updates_per_epoch,
        member_fits=[{"init_seed": seed, "best_epoch": result.best_epoch, "stop_reason": result.stop_reason}
                     for seed, result in zip(seeds, results, strict=True)],
    )


def fit_forecast(series, name, settings, *, untrained=False, init_seed=None):
    start = perf_counter()
    variant = FORECAST_VARIANTS[name]
    if variant.ensemble:
        return fit_ensemble_forecast(series, settings, untrained=untrained)
    objective = variant.objective
    steps = variant.steps
    train_ends = training_ends(series, settings.window, steps, "train")
    val_ends = training_ends(series, settings.window, steps, "val")
    if not len(train_ends) or not len(val_ends):
        raise ValueError(f"need clean train windows and normal val endpoints, got {len(train_ends)} and {len(val_ends)}")
    rng = np.random.default_rng(settings.seed)
    if settings.train_cap is not None and len(train_ends) > settings.train_cap:
        train_ends = rng.choice(train_ends, size=settings.train_cap, replace=False)
    train_batch = training_batch_size(len(train_ends))
    updates = math.ceil(len(train_ends) / train_batch)
    torch.manual_seed(settings.seed)
    windows = forecast_windows(series, variant, settings)
    model = build_forecast(name, settings)
    if init_seed is not None and init_seed != settings.seed:
        # Restore the original CPU RNG stream after drawing the alternative weights.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(init_seed)
            model = build_forecast(name, settings)
    model = model.to(windows.device)
    val_ends = torch.as_tensor(val_ends, device=windows.device)
    diagnostic_ends = torch.as_tensor(train_ends, device=windows.device)
    initial_train = objective_metrics(model, windows, diagnostic_ends, settings.batch_size, objective, steps)["val_loss"]
    initial_val = objective_metrics(model, windows, val_ends, settings.batch_size, objective, steps)["val_loss"]
    if untrained:
        _synchronize(windows.device)
        return FitResult(model, [], None, len(train_ends), len(val_ends), perf_counter() - start,
                         "untrained", initial_val, train_batch, updates, initial_train)

    pretraining = None
    frozen = variant.pretraining == "headonly"
    if variant.pretraining:
        pretraining = pretrain_encoder(model.rnn, windows, train_ends, val_ends, train_batch, settings)
    if frozen:
        model.rnn.requires_grad_(False)
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=settings.learning_rate)
    history = []
    best_state, best_epoch, best_loss = None, None, float("inf")
    stop_reason = "epoch_cap"
    for epoch in range(1, settings.epochs + 1):
        model.train()
        if frozen:
            model.rnn.eval()
        shuffled = torch.as_tensor(rng.permutation(train_ends), device=windows.device)
        train_total = torch.zeros((), device=windows.device)
        for ends in shuffled.split(train_batch):
            inputs, targets, context = training_batch(windows, ends, steps)
            optimizer.zero_grad(set_to_none=True)
            loss = forecast_loss(model(inputs, context), targets, objective)
            loss.backward()
            optimizer.step()
            train_total += loss.detach() * len(ends)
        validation = objective_metrics(model, windows, val_ends, settings.batch_size, objective, steps)
        val_loss = validation["val_loss"]
        if not math.isfinite(val_loss):
            raise RuntimeError("non-finite validation loss")
        history.append({"epoch": epoch, "train_loss": train_total.item() / len(train_ends),
                        "trained_windows": len(train_ends), **validation})
        if epoch >= settings.min_best_epoch and val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if best_epoch is not None and epoch - best_epoch >= settings.patience:
            stop_reason = "early_stopping"
            break
    if best_state is None:
        raise RuntimeError("training finished before an eligible checkpoint was reached")
    model.load_state_dict(best_state)
    best_train = objective_metrics(model, windows, diagnostic_ends, settings.batch_size, objective, steps)["val_loss"]
    _synchronize(windows.device)
    result = FitResult(model, history, best_epoch, len(train_ends), len(val_ends), perf_counter() - start,
                       stop_reason, initial_val, train_batch, updates, initial_train, best_train)
    return ContrastiveFitResult(**vars(result), pretraining=pretraining) if pretraining is not None else result


@torch.inference_mode()
def score_forecast(model, series, name, settings):
    variant = FORECAST_VARIANTS[name]
    raw = np.full(len(series.values), np.nan)
    ends = window_ends(series, settings.window, reconstruction=False)
    ends = ends[series.splits[ends] != "train"]
    if not len(ends):
        return raw
    windows = forecast_windows(series, variant, settings)
    model.eval()
    for batch in torch.as_tensor(ends, device=windows.device).split(settings.batch_size):
        inputs, targets, context = windows.batch(batch)
        prediction = model(inputs, context)
        if variant.steps > 1:
            prediction = prediction[:, :1]
        scores = forecast_error(prediction, targets, variant.objective)
        raw[batch.cpu().numpy()] = scores.squeeze(-1).cpu().numpy()
    return raw
