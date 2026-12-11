"""Recompute the three statistical detectors and compare their P3 PR-AUCs."""

import json
import sys
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import hc_measure as hc, p3_final as p3
from src.run import window_steps, write_json

STAT_DIR = ROOT / "results" / "stat_compare"
DETECTORS = ("rolling_z", "stl_resid", "rolling_stats")
TARGET_TYPES = {1: "Point", 2: "Collective", 3: "Contextual"}
TOLERANCE = 1e-6


def rolling_z(values, window, floor, scores):
    previous = sliding_window_view(values[:-1], window, axis=0)
    center = previous.mean(axis=1)
    scale = np.maximum(previous.std(axis=1), floor)
    scores[window:] = np.abs(values[window:] - center) / scale


def stl_resid(values, train, window, period, floor, scores):
    positions = np.arange(values.size)
    phases = positions % period
    seasonal = STL(values[train], period=period, robust=True).fit().seasonal
    train_phases = phases[train]
    phase_totals = np.bincount(train_phases, weights=seasonal, minlength=period)
    phase_counts = np.bincount(train_phases, minlength=period)
    profile = np.full(period, np.nan)
    np.divide(phase_totals, phase_counts, out=profile, where=phase_counts > 0)

    deseasoned = values - profile[phases]
    history = max(window, 3)
    if values.size <= history:
        return
    previous = sliding_window_view(deseasoned[:-1], history, axis=0)
    residuals = deseasoned[history:] - np.median(previous, axis=1)
    train_residuals = residuals[train[history:] & np.isfinite(residuals)]
    mad = 0.0
    if train_residuals.size:
        mad = np.median(np.abs(train_residuals - np.median(train_residuals)))
    scores[history:] = np.abs(residuals) / (1.4826 * mad if mad > 0 else floor)


def rolling_stats(values, window, period, floor, scores):
    windows = sliding_window_view(values, period + window, axis=0)
    reference, recent = windows[:, :period], windows[:, period:]
    reference_scale = np.maximum(reference.std(axis=1), floor)
    recent_scale = np.maximum(recent.std(axis=1), floor)
    mean_change = np.abs(recent.mean(axis=1) - reference.mean(axis=1)) / reference_scale
    scale_change = np.abs(np.log(recent_scale / reference_scale))
    scores[period + window - 1:] = np.maximum(mean_change, scale_change)


def detector_score(model, values, splits, labels, window, period):
    """Return a score per observation, with train and incomplete windows masked."""
    if model not in DETECTORS:
        raise ValueError(f"unknown detector: {model}")

    values = np.asarray(values, dtype=np.float64)
    train = np.asarray(splits) == "train"
    normal = values[train & (np.asarray(labels) == 0)]
    normal_std = normal.std() if normal.min() != normal.max() else 0.0
    floor = 1e-3 * normal_std if normal_std > 0 else 1e-6
    scores = np.full(values.size, np.nan)

    if model == "rolling_z" and values.size > window:
        rolling_z(values, window, floor, scores)
    elif model == "stl_resid":
        stl_resid(values, train, window, period, floor, scores)
    elif model == "rolling_stats" and values.size >= period + window:
        rolling_stats(values, window, period, floor, scores)

    scores[train] = np.nan
    return scores


def evaluate(chosen):
    hc.require_access(p3.SYNTH)
    # read_data always reconstructs the existing mixed Fisher score.
    config = hc.fit_config(p3.SYNTH, p3.fusion.COMPOSITIONS["mixed"], hc.SEEDS)
    config["untrained"] = False
    data = p3.read_data(p3.SYNTH, p3.RESULTS, config)
    statistical = p3.STATISTICAL
    p3.STATISTICAL = (*statistical, *DETECTORS)
    try:
        rows = []
        for model in DETECTORS:
            for sid, (entry, series) in data.inputs.items():
                window = max(2, window_steps(chosen[model], float(entry["interval_minutes"])))
                raw = detector_score(
                    model, series.frame["value"].to_numpy(), series.splits, series.labels,
                    window, int(entry["period_daily"]),
                )
                data.scores[sid, model, hc.SEEDS[0]] = (window, raw)

            for rq, kind in TARGET_TYPES.items():
                row = p3.pair_estimate(data, (model,), rq)
                rows.append({"model": model, "type": kind, "value": row["value"],
                             "ci95": row["ci95"], "sources": row["sources"]})
        return rows
    finally:
        p3.STATISTICAL = statistical


def compare(independent_rows, lead_rows):
    reference = {(row["model"], row["type"]): row for row in lead_rows}
    comparisons = []
    for independent in independent_rows:
        model, kind = independent["model"], independent["type"]
        lead = reference[model, kind]
        difference = independent["value"] - lead["value"]
        ci_difference = [a - b for a, b in zip(independent["ci95"], lead["ci95"], strict=True)]
        matches = (abs(difference) <= TOLERANCE
                   and all(abs(delta) <= TOLERANCE for delta in ci_difference)
                   and independent["sources"] == lead["sources"])
        comparisons.append({"model": model, "type": kind, "independent": independent,
                            "lead": lead, "difference": difference,
                            "ci95_difference": ci_difference, "matches": matches})
    return comparisons


def main():
    chosen = json.loads((STAT_DIR / "dev_window_choice.json").read_text())["chosen"]
    independent = evaluate(chosen)
    verification = STAT_DIR / "verify"
    write_json(verification / "pr_auc.json", independent)
    lead = json.loads((STAT_DIR / "pr_auc.json").read_text())
    comparisons = compare(independent, lead)
    write_json(verification / "comparison.json", {"tolerance": TOLERANCE, "rows": comparisons})
    print(f"{sum(row['matches'] for row in comparisons)}/{len(comparisons)} rows match")


if __name__ == "__main__":
    main()
