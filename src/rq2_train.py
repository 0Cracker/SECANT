"""Fit and score RQ2 variants on the existing LSTM-AE training schedule."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from .data import calendar_slots, context_features, window_ends
from .models import baseline_scores
from .rq2_models import RQ2_AUTOENCODERS, WINDOW_ERROR_AUTOENCODERS, build_autoencoder
from .train import FitResult, WindowBatches, _synchronize, _train_mse, _validation
from .train import fit, learned_scores, training_batch_size


def calendar_residuals(series, *, center=True, scale_by_slot=True):
    """Apply calendar centering and/or scaling fitted on normal training data."""
    times = series.timestamps
    slots = calendar_slots(times)
    days = times.day_of_week
    normal = (series.splits == "train") & (series.labels == 0)
    keys = pd.DataFrame({"day": days, "slot": slots, "value": series.values})
    train = keys.loc[normal]
    weekly = train.groupby(["day", "slot"]).value.agg(["size", "median"])
    weekly_center = weekly["median"].where(weekly["size"] >= 3)
    expected = weekly_center.reindex(pd.MultiIndex.from_arrays([days, slots])).to_numpy()
    daily_center = train.groupby("slot").value.median()
    fallback = daily_center.reindex(slots).fillna(train.value.median()).to_numpy()
    residual = series.values - np.where(np.isfinite(expected), expected, fallback)
    if not scale_by_slot:
        return replace(series, values=residual.astype(np.float32))

    absolute_train = pd.Series(np.abs(residual[normal]), index=slots[normal])
    local_mad = absolute_train.groupby(level=0).median().reindex(slots).to_numpy()
    pooled_scale = 1.4826 * absolute_train.median()
    scale = np.where(local_mad > 0, 1.4826 * local_mad, pooled_scale if pooled_scale > 0 else 1.0)
    # The scale was fitted in standardized units. Restore the original zero for scale-only input.
    numerator = residual if center else series.frame.value.to_numpy() / series.train_std
    return replace(series, values=(numerator / scale).astype(np.float32))


def autoencoder_input(series, name):
    if name == "ae_calcenter":
        return calendar_residuals(series, scale_by_slot=False)
    if name == "ae_calscale":
        return calendar_residuals(series, center=False)
    if RQ2_AUTOENCODERS[name].calendar_residuals:
        return calendar_residuals(series)
    return series


def score_calendar_segment_statistics(series, window):
    return baseline_scores("segment_statistics", calendar_residuals(series), window)


class CalendarWindowBatches(WindowBatches):
    def __init__(self, series, settings):
        super().__init__(series, "lstm_ae", settings, fitting=False)
        calendar = torch.as_tensor(context_features(series, "calendar"), device=self.device)
        self.calendar_windows = calendar.unfold(0, settings.window, 1).transpose(1, 2)

    def batch(self, ends):
        inputs, targets, _ = super().batch(ends)
        context = self.calendar_windows.index_select(0, ends - self.history)
        return inputs, targets, context


def fit_autoencoder(series, name, settings, *, untrained=False):
    variant = RQ2_AUTOENCODERS[name]
    architecture = variant.architecture
    if variant.hidden is not None:
        settings = replace(settings, hidden=variant.hidden)
    series = autoencoder_input(series, name)
    if architecture == "plain":
        return fit(series, "lstm_ae", settings, untrained=untrained, measure_initial=True)

    start = perf_counter()
    device = torch.device(settings.device)
    torch.manual_seed(settings.seed)
    if not 0 < settings.latent < settings.window:
        raise ValueError(f"{name}: window ({settings.window}) must exceed positive latent size ({settings.latent})")
    model = build_autoencoder(name, settings.hidden, settings.latent, settings.layers, settings.dropout).to(device)
    train_ends = window_ends(series, settings.window, reconstruction=True, fit_split="train")
    val_ends = window_ends(series, settings.window, reconstruction=True, fit_split="val")
    if not len(train_ends) or not len(val_ends):
        raise ValueError(f"need clean train windows and normal val endpoints, got {len(train_ends)} and {len(val_ends)}")
    rng = np.random.default_rng(settings.seed)
    if settings.train_cap is not None and len(train_ends) > settings.train_cap:
        train_ends = rng.choice(train_ends, size=settings.train_cap, replace=False)
    train_batch = training_batch_size(len(train_ends))
    updates = (len(train_ends) + train_batch - 1) // train_batch
    windows = (CalendarWindowBatches(series, settings) if architecture == "timecond" else
               WindowBatches(series, "lstm_ae", settings, fitting=False))
    val_ends = torch.as_tensor(val_ends, device=device)
    diagnostic_ends = torch.as_tensor(train_ends, device=device)
    initial_train = _train_mse(model, windows, diagnostic_ends, settings.batch_size)
    initial_val = _validation(model, windows, val_ends, settings.batch_size)["val_loss"]
    if untrained:
        _synchronize(device)
        return FitResult(model, [], None, len(train_ends), len(val_ends), perf_counter() - start,
                         "untrained", initial_val, train_batch, updates, initial_train)

    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    history = []
    best_state, best_epoch, best_loss = None, None, float("inf")
    stop_reason = "epoch_cap"
    for epoch in range(1, settings.epochs + 1):
        model.train()
        shuffled = torch.as_tensor(rng.permutation(train_ends), device=device)
        train_total = torch.zeros((), device=device)
        for ends in shuffled.split(train_batch):
            inputs, target, context = windows.batch(ends)
            optimizer.zero_grad(set_to_none=True)
            if architecture == "memory":
                prediction, weights = model.reconstruct(inputs)
                entropy = -(weights * weights.clamp_min(1e-12).log()).sum(dim=-1).mean()
                error = F.mse_loss(prediction, target) + 0.0002 * entropy
            else:
                error = F.mse_loss(model(inputs, context), target)
            error.backward()
            optimizer.step()
            train_total += error.detach() * len(ends)
        validation = _validation(model, windows, val_ends, settings.batch_size)
        loss = validation["val_loss"]
        if not np.isfinite(loss):
            raise RuntimeError("non-finite validation loss")
        history.append({"epoch": epoch, "train_loss": train_total.item() / len(train_ends),
                        "trained_windows": len(train_ends), **validation})
        if epoch >= settings.min_best_epoch and loss < best_loss:
            best_epoch, best_loss = epoch, loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if best_epoch is not None and epoch - best_epoch >= settings.patience:
            stop_reason = "early_stopping"
            break
    if best_state is None:
        raise RuntimeError("training finished before an eligible checkpoint was reached")
    model.load_state_dict(best_state)
    best_train = _train_mse(model, windows, diagnostic_ends, settings.batch_size)
    _synchronize(device)
    return FitResult(model, history, best_epoch, len(train_ends), len(val_ends), perf_counter() - start,
                     stop_reason, initial_val, train_batch, updates, initial_train, best_train)


@torch.inference_mode()
def score_autoencoder(model, series, name, settings):
    variant = RQ2_AUTOENCODERS[name]
    series = autoencoder_input(series, name)
    time_conditioned = variant.architecture == "timecond"
    window_error = name in WINDOW_ERROR_AUTOENCODERS
    if not time_conditioned and not window_error:
        return learned_scores(model, series, "lstm_ae", settings)

    raw = np.full(len(series.values), np.nan)
    ends = window_ends(series, settings.window, reconstruction=True)
    ends = ends[series.splits[ends] != "train"]
    if not len(ends):
        return raw
    windows = (CalendarWindowBatches(series, settings) if time_conditioned else
               WindowBatches(series, "lstm_ae", settings, fitting=False))
    model.eval()
    for batch in torch.as_tensor(ends, device=windows.device).split(settings.batch_size):
        inputs, target, context = windows.batch(batch)
        output = model(inputs, context)
        error = ((output - target).square().mean(dim=1) if window_error else
                 (output[:, -1] - target[:, -1]).square())
        raw[batch.cpu().numpy()] = error.cpu().numpy()
    return raw
