"""Load contract series and prepare causal inputs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


COLUMNS = ("timestamp", "value", "label", "anomaly_type", "subtype", "event_id", "split")
SPLITS = ("train", "val", "test")
CONTEXT_MODES = ("full", "calendar", "lags")


@dataclass(frozen=True)
class Series:
    frame: pd.DataFrame
    values: np.ndarray
    train_mean: float
    train_std: float

    @property
    def timestamps(self):
        return pd.DatetimeIndex(self.frame["timestamp"])

    @property
    def labels(self):
        return self.frame["label"].to_numpy()

    @property
    def splits(self):
        return self.frame["split"].to_numpy()


def load_series(path: str | Path) -> Series:
    return prepare_series(pd.read_csv(path, keep_default_na=False))


def prepare_series(frame: pd.DataFrame) -> Series:
    if missing := set(COLUMNS).difference(frame.columns):
        raise ValueError(f"missing series columns: {sorted(missing)}")
    frame = frame.loc[:, list(COLUMNS)].copy().reset_index(drop=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601", utc=True)
    times = frame["timestamp"]
    if times.isna().any() or not times.is_monotonic_increasing or times.duplicated().any():
        raise ValueError("timestamps must be present, strictly increasing and unique")
    raw = pd.to_numeric(frame["value"]).to_numpy(dtype=np.float64)
    labels = pd.to_numeric(frame["label"])
    if not np.isfinite(raw).all() or not labels.isin((0, 1)).all():
        raise ValueError("values must be finite and labels binary")
    frame["value"] = raw
    frame["label"] = labels.astype(np.int8)
    if not frame["anomaly_type"].isin(("normal", "Point", "Collective", "Contextual", "Unclear")).all():
        raise ValueError("unknown anomaly_type")
    event_ids = pd.to_numeric(frame["event_id"])
    if (event_ids[frame["label"] == 0] != 0).any():
        raise ValueError("normal rows must have event_id=0")
    order = pd.Categorical(frame["split"], categories=SPLITS, ordered=True)
    if (order.codes < 0).any() or (np.diff(order.codes) < 0).any():
        raise ValueError("splits must be chronological: train, val, test")
    normal_train = raw[(order.codes == 0) & (frame["label"].to_numpy() == 0)]
    if not normal_train.size:
        raise ValueError("at least one normal train observation is required")
    mean = float(normal_train.mean())
    scale = float(normal_train.std()) or 1.0
    return Series(frame, ((raw - mean) / scale).astype(np.float32), mean, scale)


def window_ends(
    series: Series, window: int, *, reconstruction: bool, fit_split: str | None = None,
) -> np.ndarray:
    """Require a clean train window or a normal validation endpoint with enough history."""
    if window < 1 or fit_split not in (None, "train", "val"):
        raise ValueError("window must be positive and fit_split must be train, val or None")
    history = window - int(reconstruction)
    ends = np.arange(history, len(series.values), dtype=np.int64)
    if fit_split is None:
        return ends
    usable = (series.splits == fit_split) & (series.labels == 0)
    if fit_split == "val":
        return ends[usable[ends]]
    excluded = np.r_[0, np.cumsum(~usable)]
    return ends[excluded[ends + 1] == excluded[ends - history]]


def calendar_slots(timestamps: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray(timestamps.hour * 3600 + timestamps.minute * 60 + timestamps.second)


def context_features(series: Series, mode: str, *, fitting: bool = False) -> np.ndarray:
    """Known calendar and strictly earlier observations, with masks for unavailable lags."""
    if mode not in CONTEXT_MODES:
        raise ValueError(f"unknown context mode: {mode}")
    times = series.timestamps
    columns = []
    if mode in ("full", "calendar"):
        clock = calendar_slots(times) * (2 * np.pi / 86400)
        weekday = np.asarray(times.day_of_week) * (2 * np.pi / 7)
        columns.extend((np.sin(clock), np.cos(clock), np.sin(weekday), np.cos(weekday)))
    if mode in ("full", "lags"):
        for days in (1, 7):
            source = times.get_indexer(times - pd.Timedelta(days=days))
            available = source >= 0
            if fitting:
                available &= series.labels[source.clip(min=0)] == 0
            lag = np.zeros(len(times), dtype=np.float32)
            lag[available] = series.values[source[available]]
            columns.extend((lag, available))
    return np.column_stack(columns).astype(np.float32)
