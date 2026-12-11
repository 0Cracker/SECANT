"""Causal score aggregation, threshold fitting and aligned test metrics."""

import numpy as np
import pandas as pd

from scripts.metrics import evaluate


def aggregate_scores(raw, window: int) -> pd.DataFrame:
    if window < 1:
        raise ValueError("aggregation window must be positive")
    scores = pd.Series(raw, dtype=float)
    return pd.DataFrame({
        "point": scores,
        "window_mean": scores.rolling(window, min_periods=1).mean().where(scores.notna()),
        "ewma": scores.ewm(span=window, adjust=False, ignore_na=True).mean().where(scores.notna()),
    })


def post_event_mask(labels, window: int) -> np.ndarray:
    """Mark W observations from the first observation after each positive run."""
    if window < 0:
        raise ValueError("post-event window must be nonnegative")
    labels = np.asarray(labels, dtype=bool)
    starts = np.flatnonzero(labels[:-1] & ~labels[1:]) + 1
    markers = np.full(len(labels), -window - 1)
    markers[starts] = starts
    return (np.arange(len(labels)) - np.maximum.accumulate(markers) < window) & ~labels


def threshold_points(scores, series, post_window):
    val = series.splits == "val"
    eligible = val & (series.labels == 0) & ~post_event_mask(val & (series.labels == 1), post_window)
    return scores.loc[eligible].replace([np.inf, -np.inf], np.nan)


def fit_thresholds(scores: pd.DataFrame, series, *, post_window: int | None = None,
                   min_points: int = 50) -> dict[str, float | None]:
    if post_window is None:
        deltas = np.diff(series.timestamps.as_unit("ns").asi8) / 60e9
        interval = float(np.median(deltas)) if len(deltas) else 60
        post_window = min(96, int(np.ceil(1440 / interval)))
    points = threshold_points(scores, series, post_window)
    thresholds = {}
    for column in points:
        values = points[column].dropna()
        thresholds[column] = float(values.quantile(0.99)) if len(values) >= max(1, min_points) else None
    return thresholds


def evaluate_scores(scores: pd.DataFrame, series, thresholds, *, vus_window=100) -> dict:
    results = {}
    for column, threshold in thresholds.items():
        test = series.splits == "test"
        if not test.any():
            raise ValueError("no test observations")
        values = scores.loc[test, column].to_numpy()
        labels = series.labels[test]
        finite = np.isfinite(values)
        covered = np.flatnonzero(finite)
        if not len(covered) or not finite[covered[0]:].all():
            raise ValueError(f"{column}: test scores must cover a contiguous suffix")
        values, labels = values[finite], labels[finite]
        metrics = evaluate(labels, values, threshold=threshold if threshold is not None else np.finfo(float).max,
                           vus_window=vus_window)
        if threshold is None:
            for key in ("Event Recall", "FPR", "Precision", "Recall", "F1"):
                metrics[key] = float("nan")
            metrics.update(scored_test_rows=int(finite.sum()), total_test_rows=len(finite))
            results[column] = metrics
            continue
        alerts = values >= threshold
        tp = int(np.sum(alerts & (labels == 1)))
        count_alerts, count_anomalies = int(alerts.sum()), int(labels.sum())
        metrics.update({
            "Precision": tp / count_alerts if count_alerts else float("nan"),
            "Recall": tp / count_anomalies if count_anomalies else float("nan"),
            "F1": 2 * tp / (count_alerts + count_anomalies)
            if count_alerts + count_anomalies else float("nan"),
            "scored_test_rows": int(finite.sum()),
            "total_test_rows": len(finite),
        })
        results[column] = metrics
    return results
