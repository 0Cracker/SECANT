"""Train or score one detector on one chronological contract series."""

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import CONTEXT_MODES, context_features, load_series, window_ends
from src.models import BASELINES, LEARNED_MODELS, RECONSTRUCTION, baseline_scores, build_model
from src.scoring import aggregate_scores, evaluate_scores, fit_thresholds


@dataclass(frozen=True)
class Settings:
    window: int = 48
    hidden: int = 32
    batch_size: int = 128
    epochs: int = 40
    patience: int = 5
    train_cap: int | None = 5000
    seed: int = 0
    learning_rate: float = 0.001
    device: str = "cpu"
    context: str = "full"
    layers: int = 1
    dropout: float = 0.0
    latent: int | None = None
    min_best_epoch: int = 1

    def __post_init__(self):
        if min(self.window, self.hidden, self.batch_size, self.epochs, self.patience) < 1:
            raise ValueError("window, hidden, batch_size, epochs and patience must be positive")
        if self.train_cap is not None and self.train_cap < 1:
            raise ValueError("train_cap must be positive or None")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.context not in CONTEXT_MODES:
            raise ValueError(f"unknown context mode: {self.context}")
        if self.layers < 1 or not 0 <= self.dropout < 1 or (self.latent is not None and self.latent < 1):
            raise ValueError("invalid layer, dropout or latent size")
        if not 1 <= self.min_best_epoch <= self.epochs:
            raise ValueError("min_best_epoch must be within the training schedule")


@dataclass
class FitResult:
    model: nn.Module
    history: list[dict]
    best_epoch: int | None
    train_windows: int
    val_windows: int
    seconds: float
    stop_reason: str
    initial_val_loss: float | None = None
    train_batch_size: int | None = None
    updates_per_epoch: int | None = None
    initial_train_loss: float | None = None
    best_train_loss: float | None = None

    @property
    def best_validation(self):
        return self.history[self.best_epoch - 1] if self.best_epoch else {}


class WindowBatches:
    """Store each observation once and gather only the current batch of windows."""

    def __init__(self, series, name, settings, *, fitting, mask_values=False):
        self.reconstruction = name in RECONSTRUCTION
        self.series = series
        self.history = settings.window - int(self.reconstruction)
        self.device = torch.device(settings.device)
        self.values = torch.as_tensor(series.values, device=self.device)
        self.context = None
        inputs = self.values.unsqueeze(1)
        if mask_values:
            anomalous = torch.as_tensor(series.labels == 1, device=self.device)
            inputs = inputs.masked_fill(anomalous[:, None], 0)
        if name == "context_lstm":
            features = context_features(series, settings.context, fitting=fitting)
            self.context = torch.as_tensor(features, device=self.device)
            inputs = torch.cat((inputs, self.context), dim=1)
        self.windows = inputs.unfold(0, settings.window, 1).transpose(1, 2)

    @cached_property
    def valid_targets(self):
        normal = torch.as_tensor(self.series.labels == 0, device=self.device)
        return normal.unfold(0, self.history + 1, 1)

    def batch(self, ends):
        inputs = self.windows.index_select(0, ends - self.history)
        target = inputs.squeeze(-1) if self.reconstruction else self.values[ends, None]
        context = None if self.context is None else self.context[ends]
        return inputs, target, context


def _synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def training_batch_size(train_windows):
    """Aim for about twenty updates per epoch, subject to the batch size bounds."""
    return min(128, max(16, math.ceil(train_windows / 20)))


@torch.inference_mode()
def _train_mse(model, windows, ends, batch_size):
    """Measure a fixed checkpoint on the sampled clean train windows with dropout off."""
    model.eval()
    total = torch.zeros((), device=windows.device)
    count = 0
    for batch_ends in ends.split(batch_size):
        inputs, target, context = windows.batch(batch_ends)
        total += (model(inputs, context) - target).square().sum()
        count += target.numel()
    return (total / count).item()


@torch.inference_mode()
def _validation(model, windows, ends, batch_size):
    """Use endpoint MSE for prediction and normal-coordinate window MSE for reconstruction."""
    model.eval()
    endpoint_error = torch.zeros((), device=windows.device)
    window_error = torch.zeros_like(endpoint_error)
    count = torch.zeros((), device=windows.device, dtype=torch.int64)
    for batch_ends in ends.split(batch_size):
        inputs, target, context = windows.batch(batch_ends)
        squared = (model(inputs, context) - target).square()
        endpoint_error += squared[:, -1].sum()
        if windows.reconstruction:
            normal = windows.valid_targets.index_select(0, batch_ends - windows.history)
            window_error += squared.masked_fill(~normal, 0).sum()
            count += normal.sum()
    terminal = (endpoint_error / len(ends)).item()
    loss = (window_error / count).item() if windows.reconstruction else terminal
    return {"val_loss": loss, "val_point_mse": terminal}


def fit(series, name: str, settings: Settings, *, untrained=False, time_limit=None,
        mask_val_history=False, measure_initial=False) -> FitResult:
    """Train on clean windows and select the lowest validation loss for the model objective.

    The comparison flag masks labeled anomalies only in validation inputs.
    """
    if name not in LEARNED_MODELS:
        raise ValueError(f"unknown learned model: {name}")
    start = perf_counter()
    if len(series.values) < settings.window:
        raise ValueError("series shorter than the requested window")
    device = torch.device(settings.device)
    torch.manual_seed(settings.seed)
    context_size = {"full": 8, "calendar": 4, "lags": 4}[settings.context] if name == "context_lstm" else 0
    model = build_model(name, settings.window, settings.hidden, context_size,
                        layers=settings.layers, dropout=settings.dropout, latent=settings.latent).to(device)
    if untrained and not measure_initial:
        _synchronize(device)
        return FitResult(model, [], None, 0, 0, perf_counter() - start, "untrained")
    reconstruction = name in RECONSTRUCTION
    train_ends = window_ends(series, settings.window, reconstruction=reconstruction, fit_split="train")
    val_ends = window_ends(series, settings.window, reconstruction=reconstruction, fit_split="val")
    if not len(train_ends) or not len(val_ends):
        raise ValueError(f"need clean train windows and normal val endpoints, got {len(train_ends)} and {len(val_ends)}")
    rng = np.random.default_rng(settings.seed)
    if settings.train_cap is not None and len(train_ends) > settings.train_cap:
        train_ends = rng.choice(train_ends, size=settings.train_cap, replace=False)
    train_batch = training_batch_size(len(train_ends))
    updates = math.ceil(len(train_ends) / train_batch)
    windows = WindowBatches(series, name, settings, fitting=True)
    val_windows = WindowBatches(series, name, settings, fitting=mask_val_history,
                                mask_values=mask_val_history)
    val_ends = torch.as_tensor(val_ends, device=device)
    diagnostic_ends = torch.as_tensor(train_ends, device=device) if measure_initial else None
    initial_train = _train_mse(model, windows, diagnostic_ends, settings.batch_size) if measure_initial else None
    initial = _validation(model, val_windows, val_ends, settings.batch_size)["val_loss"] if measure_initial else None
    if untrained:
        _synchronize(device)
        return FitResult(model, [], None, len(train_ends), len(val_ends),
                         perf_counter() - start, "untrained", initial, train_batch, updates, initial_train)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    loss = nn.MSELoss()
    best_state, best_epoch, best_loss = None, None, float("inf")
    history = []
    stop_reason = "epoch_cap"
    for epoch in range(1, settings.epochs + 1):
        model.train()
        shuffled = torch.as_tensor(rng.permutation(train_ends), device=device)
        train_total = torch.zeros((), device=device)
        trained = 0
        for batch_ends in shuffled.split(train_batch):
            inputs, target, context = windows.batch(batch_ends)
            optimizer.zero_grad(set_to_none=True)
            error = loss(model(inputs, context), target)
            error.backward()
            optimizer.step()
            train_total += error.detach() * len(batch_ends)
            trained += len(batch_ends)
            if time_limit is not None and perf_counter() - start >= time_limit:
                stop_reason = "time_limit"
                break
        validation = _validation(model, val_windows, val_ends, settings.batch_size)
        val_loss = validation["val_loss"]
        if not math.isfinite(val_loss):
            raise RuntimeError("non-finite validation loss")
        history.append({
            "epoch": epoch, "train_loss": train_total.item() / trained,
            "trained_windows": trained, **validation,
        })
        if epoch >= settings.min_best_epoch and val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if stop_reason == "time_limit" or (time_limit is not None and perf_counter() - start >= time_limit):
            stop_reason = "time_limit"
            break
        if best_epoch is not None and epoch - best_epoch >= settings.patience:
            stop_reason = "early_stopping"
            break
    if best_state is None:
        raise RuntimeError("training finished before an eligible checkpoint was reached")
    model.load_state_dict(best_state)
    best_train = _train_mse(model, windows, diagnostic_ends, settings.batch_size) if measure_initial else None
    _synchronize(device)
    return FitResult(model, history, best_epoch, len(train_ends), len(val_ends),
                     perf_counter() - start, stop_reason, initial, train_batch, updates, initial_train, best_train)


@torch.inference_mode()
def learned_scores(model, series, name, settings):
    """Score val/test at timestamp t without accessing any observation after t."""
    raw = np.full(len(series.values), np.nan)
    ends = window_ends(series, settings.window, reconstruction=name in RECONSTRUCTION)
    ends = ends[series.splits[ends] != "train"]
    if not len(ends):
        return raw
    windows = WindowBatches(series, name, settings, fitting=False)
    model.eval()
    indexes = torch.as_tensor(ends, device=windows.device)
    scores = []
    for batch_ends in indexes.split(settings.batch_size):
        inputs, target, context = windows.batch(batch_ends)
        outputs = model(inputs, context)
        scores.append((outputs[:, -1] - target[:, -1]).square().cpu().numpy())
    raw[ends] = np.concatenate(scores)
    return raw


def _json_metrics(metrics):
    return {
        score: {name: value if math.isfinite(value) else None for name, value in row.items()}
        for score, row in metrics.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", type=Path, help="contract series/<series_id>.csv")
    parser.add_argument("--model", choices=LEARNED_MODELS + BASELINES, required=True)
    parser.add_argument("--output", type=Path, required=True, help="score CSV path")
    defaults = Settings()
    for flag in ("window", "hidden", "batch_size", "epochs", "patience", "train_cap", "seed", "learning_rate"):
        default = getattr(defaults, flag)
        parser.add_argument("--" + flag.replace("_", "-"), type=type(default), default=default)
    parser.add_argument("--device", default=defaults.device)
    parser.add_argument("--context", choices=CONTEXT_MODES, default=defaults.context)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--aggregation-window", type=int, help="defaults to the model window")
    parser.add_argument("--latent", type=int, help="reconstruction bottleneck size (default: 8)")
    parser.add_argument("--untrained", action="store_true", help="score a seeded random-weight control")
    parser.add_argument("--metrics", action="store_true", help="evaluate test scores with official VUS")
    parser.add_argument("--vus-window", type=int, default=100)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a .csv path")
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.untrained and args.model in BASELINES:
        parser.error("--untrained requires a learned model")
    settings = Settings(**{
        key: (getattr(args, key) or None) if key == "train_cap" else getattr(args, key)
        for key in asdict(defaults) if hasattr(args, key)
    })
    series = load_series(args.series)
    metadata = {"model": args.model, "settings": asdict(settings)}
    if args.model in LEARNED_MODELS:
        result = fit(series, args.model, settings, untrained=args.untrained)
        raw = learned_scores(result.model, series, args.model, settings)
        metadata.update({key: value for key, value in vars(result).items() if key != "model"})
    else:
        raw = baseline_scores(args.model, series, settings.window)
    aggregation_window = settings.window if args.aggregation_window is None else args.aggregation_window
    scores = aggregate_scores(raw, aggregation_window)
    thresholds = fit_thresholds(scores, series)
    metadata.update({
        "aggregation_window": aggregation_window,
        "normalization": {"train_mean": series.train_mean, "train_std": series.train_std},
        "thresholds": thresholds,
    })
    if args.metrics:
        metadata["metrics"] = _json_metrics(evaluate_scores(scores, series, thresholds, vus_window=args.vus_window))
    output = series.frame.join(scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
