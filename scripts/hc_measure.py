"""Measure a SECANT candidate with the fixed hillclimb protocol."""

import argparse
import json
import logging
import multiprocessing as mp
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import evaluate
from src.data import calendar_slots
from src.models import BASELINES, LEARNED_MODELS
from src.rq1_models import RQ1_VARIANTS, rq1_diagnostics
from src.rq2_models import CALENDAR_SEGMENT_STATISTICS, RQ2_AUTOENCODERS
from src.rq3_models import FORECAST_VARIANTS
from src.run import CONTEXT_VARIANTS, read_config, run

LOG = logging.getLogger("secant.hillclimb")
DATA_ROOT = ROOT / "data/eval"
DATASETS = ("synth_dev2", "synth_eval2")
SEEDS = (0, 1, 2)
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0
HORIZONS = dict(mlp="24h", rnn="12h", lstm="24h", mlp_ae="24h", lstm_ae="12h",
                context_lstm="24h", context_lstm_calendar="24h", context_lstm_lags="24h")
HORIZONS.update(dict.fromkeys(RQ2_AUTOENCODERS, "12h"))
HORIZONS["ae_calres_long"] = "24h"
MODELS = (*BASELINES, *LEARNED_MODELS, *CONTEXT_VARIANTS, *RQ2_AUTOENCODERS, CALENDAR_SEGMENT_STATISTICS)
LEARNED = set(LEARNED_MODELS) | CONTEXT_VARIANTS.keys() | RQ2_AUTOENCODERS.keys()
HORIZONS.update(dict.fromkeys(FORECAST_VARIANTS, "24h"))
MODELS += tuple(FORECAST_VARIANTS)
LEARNED.update(FORECAST_VARIANTS)
HORIZONS.update(dict.fromkeys(RQ1_VARIANTS, "24h"))
MODELS += tuple(RQ1_VARIANTS)
LEARNED.update(RQ1_VARIANTS)
SUBTYPES = {
    "Point": ("global_spike:1", "global_spike:2", "global_spike:3", "global_spike:5",
              "local_spike:2", "local_spike:3", "local_spike:4", "local_spike:6"),
    "Collective": ("level_shift", "amplitude_reduction", "variance_increase", "seasonal_removal"),
    "Contextual": ("day_profile_swap", "peak_missing", "offpeak_peak"),
}
TARGETS = {1: ("global_spike:1", "global_spike:2", *SUBTYPES["Point"][4:]),
           2: SUBTYPES["Collective"][:3], 3: SUBTYPES["Contextual"],
           4: tuple(key for keys in SUBTYPES.values() for key in keys)}
FPR = ("FPR", "FPR_echo_7d")


def require_access(dataset):
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset: {dataset}")
    if dataset == "synth_eval2" and os.environ.get("SECANT_OPEN_EVAL") != "1":
        raise ValueError("synth_eval2 is sealed; final evaluation requires SECANT_OPEN_EVAL=1")


def fit_config(dataset, models, seeds):
    e0 = read_config(ROOT / "configs/e0.yaml")
    return dict(experiment="hc_measure", datasets=[dataset], horizons=["2h"],
                models=[dict(id=name, horizons=[HORIZONS.get(name, "2h")]) for name in models],
                seeds=list(seeds), training=e0["training"], untrained=True,
                devices={"mps_workers": 1, "mps_models": ["lstm_ae"], "cpu_workers": 6,
                         "cpu_fallback_workers": 6},
                evaluation={"aggregation": {"horizon": "2h", "min_steps": 4}, "vus_window": 0})


def weak_calendar_score(series):
    """Use the existing scaled calendar residual with v3.1 sparse-cell fallback."""
    times = series.timestamps
    slots = calendar_slots(times)
    keys = pd.DataFrame({"day": times.day_of_week, "time": slots, "value": series.values})
    normal = (series.splits == "train") & (series.labels == 0)
    train = keys[normal]
    weekly = train.groupby(["day", "time"]).value.agg(["size", "median"])
    exact = weekly["median"].where(weekly["size"] >= 3)
    daily = train.groupby("time").value.median()
    prediction = exact.reindex(pd.MultiIndex.from_arrays([keys.day, keys.time])).to_numpy()
    fallback = daily.reindex(slots).fillna(train.value.median()).to_numpy()
    residual = np.abs(series.values - np.where(np.isfinite(prediction), prediction, fallback))
    fit_residual = pd.Series(residual[normal], index=slots[normal])
    by_slot = fit_residual.groupby(level=0).median().reindex(slots).to_numpy()
    overall = float(fit_residual.median())
    scale = np.where(by_slot > 0, 1.4826 * by_slot, 1.4826 * overall if overall > 0 else 1.0)
    return residual / scale


def measure_task(task):
    dataset, model, horizons, latent, seeds, data_root, results_root, options = task
    try:
        if model == "calendar_median":
            folder = data_root / dataset
            split = json.loads((data_root / "source_split.json").read_text())
            weak = {row["source"] for row in split["sources"] if row["stratum"] == "weak_cpu"}
            inputs = {sid: (entry, series) for sid, entry, series in evaluate.evaluation_inputs(folder)
                      if not evaluate.zero_train_variance(evaluate.normal_train(series))}
            records = evaluate.model_records(dataset, model, horizons, latent, seeds, results_root, inputs)
            records = ((sid, matching, window, seed,
                        weak_calendar_score(inputs[sid][1]) if inputs[sid][0]["source"] in weak else raw)
                       for sid, matching, window, seed, raw in records)
            result = evaluate.evaluate_records(dataset, model, options, inputs, evaluate.read_events(folder), records)
        else:
            result = evaluate.evaluate_model(task)
    except Exception as error:
        LOG.exception("Failed to evaluate %s", model)
        return model, None, str(error)
    return model, result, None


def candidate_keys(dataset):
    entries = evaluate.manifest_entries(DATA_ROOT / dataset)
    return {sid: (entry["injection_subtype"] if entry["injection_strength"] is None else
                  f"{entry['injection_subtype']}:{entry['injection_strength']}")
            for sid, entry in entries.items()}


def collect(dataset, models, seeds, score_root):
    require_access(dataset)
    if dataset == "synth_eval2":
        from scripts.inject_v3 import hashes

        folder = DATA_ROOT / dataset
        lock = json.loads((folder / "LOCK.json").read_text())
        if lock["dataset"] != dataset or lock["artifacts"] != hashes(folder):
            raise ValueError("synth_eval2 does not match LOCK.json")
    config = fit_config(dataset, models, seeds)
    fit_errors = run(config, DATA_ROOT, score_root)
    tasks = evaluate.evaluation_tasks(config, DATA_ROOT, score_root)
    with ProcessPoolExecutor(max_workers=min(6, len(tasks)), mp_context=mp.get_context("spawn")) as pool:
        completed = list(pool.map(measure_task, tasks))
    keys = candidate_keys(dataset)
    frames = {}
    failures = {}
    for name, result, error in completed:
        if error is not None:
            failures[name] = error
            continue
        metrics, thresholds = map(pd.DataFrame, result[:2])
        point = metrics.loc[(metrics.scope == "overall") & (metrics.aggregation == "point")].copy()
        point["key"] = point.series_id.map(keys)
        threshold = thresholds[thresholds.aggregation == "point"]
        failures_count = int((threshold.status != "fitted").sum())
        frames[name] = (point, failures_count)
    return frames, fit_errors, failures


def finite_mean(values, axis=None):
    valid = np.isfinite(values)
    totals = np.where(valid, values, 0).sum(axis=axis)
    counts = valid.sum(axis=axis)
    return np.divide(totals, counts, out=np.full_like(totals, np.nan, dtype=float), where=counts > 0)


def scope_values(point, rq, metric):
    selected = point[point.key.isin(TARGETS[rq])]
    # Replicas are averaged within source, seed, and strength before every
    # strength or subtype receives the same weight within a source.
    grouped = selected.groupby(["source", "seed", "key"], sort=True)[metric].mean()
    if rq != 4 or metric != "PR-AUC":
        return grouped.groupby(level=["source", "seed"]).mean().to_frame("target")
    kind_lookup = {key: kind for kind, keys in SUBTYPES.items() for key in keys}
    typed = grouped.reset_index().assign(kind=lambda rows: rows.key.map(kind_lookup))
    return typed.groupby(["source", "seed", "kind"])[metric].mean().unstack("kind").reindex(columns=SUBTYPES)


def score_tensor(frames, models, rq, seeds):
    values = {}
    for name in models:
        if name not in frames:
            continue
        aggregate = scope_values(frames[name][0], rq, "PR-AUC")
        if (name in BASELINES or name == CALENDAR_SEGMENT_STATISTICS) and not aggregate.empty:
            single_seed = aggregate.index.get_level_values("seed")[0]
            aggregate = pd.concat({seed: aggregate.xs(single_seed, level="seed") for seed in seeds}, names=["seed"])
            aggregate = aggregate.reorder_levels(["source", "seed"]).sort_index()
        values[name] = aggregate
    sources = sorted({source for frame in values.values() for source in frame.index.get_level_values("source")})
    index = pd.MultiIndex.from_product([sources, seeds], names=["source", "seed"])
    types = len(SUBTYPES) if rq == 4 else 1
    matrix = np.full((len(sources), len(seeds), len(models), types), np.nan)
    for column, name in enumerate(models):
        if name in values:
            matrix[:, :, column, :] = values[name].reindex(index).to_numpy().reshape(len(sources), len(seeds), types)
    return matrix, sources


def scores_after_resample(matrix, axis):
    # The final dimension is one target mean, or the three RQ4 type means.
    return finite_mean(matrix, axis=axis).min(axis=-1)


def matched_models(matrix, columns):
    """Use exactly the same source/seed/type cells for candidate and comparators."""
    paired = matrix[:, :, columns, :]
    return np.where(np.isfinite(paired).all(axis=2, keepdims=True), paired, np.nan)


def sample_indices(count, seed=BOOTSTRAP_SEED):
    return np.random.default_rng(seed).integers(count, size=(BOOTSTRAP_SAMPLES, count))


def bootstrap_scores(source_scores):
    """Resample source clusters, retaining 1,000 draws where all target types exist."""
    dimensions = source_scores.shape[1:]
    if not np.isfinite(source_scores).any(axis=0).all():
        return np.empty((0, dimensions[0]))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    chunks = []
    remaining = BOOTSTRAP_SAMPLES
    while remaining:
        picks = rng.integers(len(source_scores), size=(remaining, len(source_scores)))
        values = scores_after_resample(source_scores[picks], axis=1)
        valid = values[np.isfinite(values).all(axis=1)]
        chunks.append(valid)
        remaining -= len(valid)
    return np.concatenate(chunks)


def ci(draws, units):
    valid = draws[np.isfinite(draws)]
    if units < 2 or not len(valid):
        return [None, None]
    return list(map(float, np.quantile(valid, [.025, .975])))


def number(value):
    return float(value) if np.isfinite(value) else None


def guards(frame, rq):
    result = {}
    for metric in FPR:
        values = scope_values(frame, rq, metric)["target"]
        data = values.groupby(level="source").mean()
        result[metric] = {"value": number(data.mean()), "sources": int(data.notna().sum())}
    return result


def brief(frame, rq):
    selected = frame[frame.key.isin(TARGETS[rq])].drop_duplicates("series_id")
    unique = frame.drop_duplicates("series_id")
    return dict(series=int(len(unique)), events=int(unique.events.sum()), sources=int(unique.source.nunique()),
                target_series=int(len(selected)), target_events=int(selected.events.sum()),
                target_sources=int(selected.source.nunique()))


def report(frames, fit_errors, failures, dataset, candidate, rq, seeds):
    base = candidate.removesuffix("_untrained")
    control = f"{base}_untrained" if base in LEARNED else None
    models = list(dict.fromkeys([candidate, *BASELINES, *([control] if control else [])]))
    matrix, sources = score_tensor(frames, models, rq, seeds)
    controls = [models.index(name) for name in BASELINES]
    control_i = models.index(control) if control else None
    available = len(sources) > 0 and all(name in frames for name in models)
    detail = dict(dataset=dataset, model=candidate, rq=rq, seeds=list(seeds),
                  primary="point", target=list(TARGETS[rq]), bootstrap_requested=BOOTSTRAP_SAMPLES,
                  bootstrap_seed=BOOTSTRAP_SEED, errors=fit_errors + len(failures), evaluation_errors=failures)
    if rq == 1 and candidate in RQ1_VARIANTS:
        detail["point_diagnostics"] = rq1_diagnostics(frames, candidate, TARGETS[1])
    if candidate in frames:
        point, missing_threshold = frames[candidate]
        detail.update(counts=brief(point, rq), guards=guards(point, rq), missing_thresholds=missing_threshold)
        detail["errors"] += missing_threshold
    if not available:
        return dict(detail, pr_auc=None, untrained=None, best_no_training_baseline=None,
                    learning_gain=None, per_seed=[])
    # Point estimates describe the available model coverage. The contrast
    # takes the maximum comparator only after using identical source cells.
    source_scores = finite_mean(matrix, axis=1)
    point_estimate = scores_after_resample(source_scores, axis=0)
    relevant_sources = np.isfinite(source_scores[:, 0]).any(axis=1)
    point_draws = bootstrap_scores(source_scores[relevant_sources, :1])
    paired = matched_models(matrix, list(range(len(models))))
    pair_scores = finite_mean(paired, axis=1)
    pair_estimate = scores_after_resample(pair_scores, axis=0)
    paired_sources = np.isfinite(pair_scores[:, 0]).any(axis=1)
    pair_draws = bootstrap_scores(pair_scores[paired_sources])
    compare = controls if control_i is None else [*controls, control_i]
    gain = pair_estimate[0] - np.max(pair_estimate[compare])
    gain_draws = pair_draws[:, 0] - pair_draws[:, compare].max(axis=1)
    best = max(controls, key=lambda index: (np.nan_to_num(pair_estimate[index], nan=-np.inf), -index))
    point_units = int(relevant_sources.sum())
    pair_units = int(paired_sources.sum())
    seed_scores = scores_after_resample(matrix, axis=0)
    paired_seeds = scores_after_resample(paired, axis=0)
    per_seed = []
    for index, seed in enumerate(seeds):
        scores, matched = seed_scores[index], paired_seeds[index]
        seed_best = max(controls, key=lambda col: (np.nan_to_num(matched[col], nan=-np.inf), -col))
        seed_point = frames[candidate][0]
        if candidate not in BASELINES:
            seed_point = seed_point[seed_point.seed.eq(seed)]
        per_seed.append(dict(seed=seed, pr_auc=number(scores[0]),
                             untrained_pr_auc=number(scores[control_i]) if control_i is not None else None,
                             best_no_training_baseline=models[seed_best],
                             best_no_training_pr_auc=number(matched[seed_best]),
                             learning_gain=number(matched[0] - np.max(matched[compare])),
                             guards=guards(seed_point, rq)))
    return dict(detail,
                pr_auc=dict(value=number(point_estimate[0]), ci95=ci(point_draws[:, 0], point_units),
                            sources=point_units, bootstrap_draws=int(np.isfinite(point_draws[:, 0]).sum())),
                untrained=(dict(model=control, pr_auc=number(point_estimate[control_i]))
                           if control_i is not None else None),
                best_no_training_baseline=dict(model=models[best], pr_auc=number(pair_estimate[best])),
                learning_gain=dict(value=number(gain), ci95=ci(gain_draws, pair_units), sources=pair_units,
                                   paired_candidate_pr_auc=number(pair_estimate[0]),
                                   paired_untrained_pr_auc=number(pair_estimate[control_i]) if control_i is not None else None,
                                   bootstrap_draws=int(np.isfinite(gain_draws).sum())),
                by_type_pr_auc=({kind: number(value) for kind, value in zip(SUBTYPES, finite_mean(source_scores[:, 0], 0))}
                                if rq == 4 else None),
                best_no_training_guards=guards(frames[models[best]][0], rq), per_seed=per_seed)


def json_text(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def parse_seeds(value):
    try:
        seeds = tuple(map(int, value.split(",")))
    except ValueError as error:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from error
    if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
        raise argparse.ArgumentTypeError("seeds must be distinct nonnegative integers")
    return seeds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rq", type=int, choices=TARGETS, required=True)
    parser.add_argument("--model", choices=(*MODELS, *(f"{m}_untrained" for m in sorted(LEARNED))), required=True)
    parser.add_argument("--dataset", choices=DATASETS, default="synth_dev2")
    parser.add_argument("--seeds", type=parse_seeds, default=SEEDS)
    args = parser.parse_args(argv)
    try:
        require_access(args.dataset)
    except ValueError as error:
        parser.error(str(error))
    logging.basicConfig(level=logging.WARNING)
    base = args.model.removesuffix("_untrained")
    with tempfile.TemporaryDirectory(prefix="secant-hc-") as temporary:
        frames, errors, failures = collect(args.dataset, list(dict.fromkeys([*BASELINES, base])),
                                           args.seeds, Path(temporary))
    output = report(frames, errors, failures, args.dataset, args.model, args.rq, args.seeds)
    sys.stdout.write(json_text(output))
    return int(bool(output["errors"]))


if __name__ == "__main__":
    from scripts.hc_measure import main

    raise SystemExit(main())
