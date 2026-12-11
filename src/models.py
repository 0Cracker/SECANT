"""Four statistical baselines and six compact PyTorch detectors."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import calendar_slots, window_ends


LEARNED_MODELS = ("mlp", "rnn", "lstm", "mlp_ae", "lstm_ae", "context_lstm")
BASELINES = ("persistence", "moving_average", "calendar_median", "segment_statistics")
RECONSTRUCTION = frozenset(("mlp_ae", "lstm_ae"))
DEFAULT_LATENT = 8


@dataclass(frozen=True)
class AutoencoderVariant:
    architecture: str = "plain"
    calendar_residuals: bool = False
    hidden: int | None = None


RQ2_AUTOENCODERS = {
    "ae_calres": AutoencoderVariant(calendar_residuals=True),
    "ae_timecond": AutoencoderVariant("timecond"),
    "ae_memory": AutoencoderVariant("memory"),
    "ae_denoise": AutoencoderVariant("denoise"),
    "ae_hidden64": AutoencoderVariant(hidden=64),
    "ae_hidden128": AutoencoderVariant(hidden=128),
}


class MLP(nn.Module):
    def __init__(self, window, hidden, reconstruction, dropout, latent):
        super().__init__()
        middle = latent if reconstruction else hidden
        self.net = nn.Sequential(
            nn.Linear(window, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, middle),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(middle, window if reconstruction else 1),
        )

    def forward(self, inputs, context=None):
        return self.net(inputs.squeeze(-1))


class RecurrentPredictor(nn.Module):
    def __init__(self, hidden, *, recurrent, context_size=0, layers=1, dropout=0):
        super().__init__()
        self.rnn = recurrent(1 + context_size, hidden, batch_first=True,
                             num_layers=layers, dropout=dropout if layers > 1 else 0)
        self.head = nn.Linear(hidden + context_size, 1)

    def forward(self, inputs, context=None):
        sequence, _ = self.rnn(inputs)
        last = sequence[:, -1]
        if context is not None:
            last = torch.cat((last, context), dim=-1)
        return self.head(last)


class LSTMAutoencoder(nn.Module):
    def __init__(self, hidden, latent, layers, dropout):
        super().__init__()
        recurrent = dict(batch_first=True, num_layers=layers, dropout=dropout if layers > 1 else 0)
        self.encoder = nn.LSTM(1, latent, **recurrent)
        self.decoder = nn.LSTM(latent, hidden, **recurrent)
        self.head = nn.Linear(hidden, 1)

    def forward(self, inputs, context=None):
        _, (hidden, _) = self.encoder(inputs)
        repeated = hidden[-1].unsqueeze(1).expand(-1, inputs.shape[1], -1).contiguous()
        sequence, _ = self.decoder(repeated)
        return self.head(sequence).squeeze(-1)


def build_model(name: str, window: int, hidden: int, context_size: int = 0, *,
                layers=1, dropout=0, latent=None) -> nn.Module:
    latent = DEFAULT_LATENT if latent is None else latent
    if name in RQ2_AUTOENCODERS:
        from .rq2_models import build_autoencoder

        if not 0 < latent < window:
            raise ValueError(f"{name}: window ({window}) must exceed positive latent size ({latent})")
        return build_autoencoder(name, hidden, latent, layers, dropout)
    if name in RECONSTRUCTION and not 0 < latent < window:
        raise ValueError(f"{name}: window ({window}) must exceed positive latent size ({latent})")
    if name in ("mlp", "mlp_ae"):
        return MLP(window, hidden, name in RECONSTRUCTION, dropout, latent)
    if name == "rnn":
        return RecurrentPredictor(hidden, recurrent=nn.RNN, layers=layers, dropout=dropout)
    if name in ("lstm", "context_lstm"):
        return RecurrentPredictor(hidden, recurrent=nn.LSTM, context_size=context_size,
                                  layers=layers, dropout=dropout)
    if name == "lstm_ae":
        return LSTMAutoencoder(hidden, latent, layers, dropout)
    raise ValueError(f"unknown learned model: {name}")


def _segment_features(values, window):
    rolling = pd.Series(values, dtype=float).rolling(window)
    mean = rolling.mean().to_numpy()
    variation = rolling.std(ddof=0).to_numpy()
    differences = pd.Series(np.r_[False, np.diff(values) == 0], dtype=float)
    flatness = (differences.rolling(window - 1).mean().to_numpy()
                if window > 1 else np.zeros(len(values)))
    return np.column_stack((mean, variation, flatness))


def _calendar_scores(series, values):
    times = series.timestamps
    slots = calendar_slots(times)
    keys = pd.DataFrame({"day": times.day_of_week, "time": slots, "value": values})
    normal_train = (series.splits == "train") & (series.labels == 0)
    train = keys[normal_train]
    exact = train.groupby(["day", "time"])["value"].median()
    by_time = train.groupby("time")["value"].median()
    prediction = exact.reindex(pd.MultiIndex.from_arrays([keys.day, keys.time])).to_numpy()
    fallback = by_time.reindex(slots).fillna(train["value"].median()).to_numpy()
    residual = np.abs(values.to_numpy() - np.where(np.isfinite(prediction), prediction, fallback))
    fit_residual = pd.Series(residual[normal_train], index=slots[normal_train])
    per_slot = fit_residual.groupby(level=0).median().reindex(slots).to_numpy()
    # If all pooled residuals vanish, use the normal train spread (one in z-score units).
    overall = float(fit_residual.median())
    scale = np.where(per_slot > 0, 1.4826 * per_slot, 1.4826 * overall if overall > 0 else 1.0)
    return residual / scale


def baseline_scores(name, series, window):
    """Calculate causal deviations using normal training data for fitted references."""
    if window < 1:
        raise ValueError("window must be positive")
    values = pd.Series(series.values, dtype=float)
    if name == "persistence":
        prediction = values.shift(1)
    elif name == "moving_average":
        prediction = values.shift(1).rolling(window).mean()
    elif name == "calendar_median":
        prediction = None
        error = _calendar_scores(series, values)
    elif name == "segment_statistics":
        features = _segment_features(series.values, window)
        ends = window_ends(series, window, reconstruction=True, fit_split="train")
        if not len(ends):
            raise ValueError("no normal train windows for segment statistics")
        center = np.median(features[ends], axis=0)
        # A one-unit floor in normalized feature space also handles constant train windows.
        scale = np.maximum(np.std(features[ends], axis=0), 1.0)
        prediction = None
        error = np.max(np.abs((features - center) / scale), axis=1)
    else:
        raise ValueError(f"unknown baseline: {name}")
    if prediction is not None:
        error = np.square(values.to_numpy() - np.asarray(prediction))
    # Scores begin after calibration on the training split.
    error[series.splits == "train"] = np.nan
    return error
