"""Evaluate stored SECANT scores without refitting or looking at test labels for thresholds."""

import argparse
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.metrics import evaluate
from src.data import calendar_slots, load_series
from src.models import LEARNED_MODELS, RECONSTRUCTION
from src.run import (HORIZONS, MAX_WINDOW, atomic_write, candidate_windows, jobs_for, manifest_entries,
                     model_spec, part_metadata, read_config, safe_name, signature, window_steps)
from src.scoring import aggregate_scores, fit_thresholds, post_event_mask, threshold_points


FPR_REGIONS = ("post", "echo_1d", "echo_7d", "echo", "elsewhere")
METRICS = ("PR-AUC", "VUS-PR", "PR-AUC_no_post", "Precision", "Recall", "F1", "Event Recall", "FPR",
           *(f"FPR_{name}" for name in FPR_REGIONS))
W_TARGETS = ("type:Point", "subtype:Collective/level_shift", "subtype:Collective/amplitude_reduction", "type:Contextual")
AGGREGATIONS = ("point", "window_mean", "ewma")
SUMMARY_KEYS = ["dataset", "model", "horizon", "aggregation", "interval", "scope"]
FRAME_NAMES = ("per_series", "thresholds", "detections", "recovery", "echo_regions", "curves")
PAIR_INDEX = ["dataset", "scope", "source", "series_id", "seed"]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def alert_regions(series, events, wmax):
    """Disjoint normal regions: immediate first, then day echo, then week echo."""
    labels = series.labels
    timestamps = series.timestamps.as_unit("ns").asi8
    normal = labels == 0
    post = post_event_mask(labels, wmax)
    echo_masks = []
    assigned = post.copy()
    hour = 3_600_000_000_000
    for hours in (24, 7 * 24):
        mask = np.zeros(len(labels), dtype=bool)
        for event in events:
            past_start = timestamps[event.start]
            past_last = timestamps[event.stop - 1]
            first = np.searchsorted(timestamps, past_start + (hours - 2) * hour)
            stop = np.searchsorted(timestamps, past_last + (hours + 2) * hour, side="right")
            mask[first:stop] = True
        mask &= normal & ~assigned
        echo_masks.append(mask)
        assigned |= mask
    day, week = echo_masks
    return {"post": post, "echo_1d": day, "echo_7d": week,
            "echo": day | week, "elsewhere": normal & ~assigned}


def exact_echo_regions(series, events):
    """Match original event timestamps shifted by a day/week, with no priority filter."""
    timestamps = series.timestamps.as_unit("ns").asi8
    event_times = timestamps[indexed_positive(len(timestamps), events)]
    day = 86_400_000_000_000
    return {f"echo_exact_{days}d": np.isin(timestamps, event_times + days * day) & (series.labels == 0)
            for days in (1, 7)}


def peak_hours(series):
    """Normal times whose weekday/clock slot is in the upper quartile of train medians."""
    idx = pd.MultiIndex.from_arrays([series.timestamps.day_of_week, calendar_slots(series.timestamps)])
    train = (series.splits == "train") & (series.labels == 0)
    levels = pd.Series(series.values[train], index=idx[train]).groupby(level=[0, 1]).median()
    elevated = levels.reindex(idx).to_numpy() >= levels.quantile(.75)
    return {"normal_peak": elevated & (series.labels == 0)}


def short_normal_excursions(series):
    values = series.frame.value
    normal = series.labels == 0
    threshold = values[(series.splits == "train") & normal].quantile(.99)
    high = values.gt(threshold) & (series.splits == "test") & normal
    runs = high.ne(high.shift(fill_value=False)).cumsum()
    return {"normal_short_spike": (high & high.groupby(runs).transform("size").le(2)).to_numpy()}


def scopes_for(events):
    yield "overall", events
    typed = defaultdict(list)
    subtyped = defaultdict(list)
    for event in events:
        typed[event.anomaly_type].append(event)
        if event.subtype:
            subtyped[(event.anomaly_type, event.subtype)].append(event)
    for kind, group in sorted(typed.items()):
        yield f"type:{kind}", group
    for (kind, subtype), group in sorted(subtyped.items()):
        yield f"subtype:{kind}/{subtype}", group


def indexed_positive(length, events):
    mask = np.zeros(length, dtype=bool)
    for event in events:
        mask[event.start:event.stop] = True
    return mask


def range_metrics(score, labels, keep, threshold, alerts, events, regions, vus_window, cache):
    key = (keep.tobytes(), labels[keep].tobytes())
    if key not in cache:
        covered = keep & ~regions["post"]
        if keep.any():
            metric = evaluate(labels[keep], score[keep],
                              threshold=threshold if threshold is not None else np.finfo(float).max,
                              vus_window=vus_window)
        else:
            metric = {"PR-AUC": np.nan, "VUS-PR": np.nan}
        if (covered & labels).any():
            from sklearn.metrics import average_precision_score

            no_post = float(average_precision_score(labels[covered], score[covered]))
        else:
            no_post = np.nan
        cache[key] = {"PR-AUC": metric["PR-AUC"], "VUS-PR": metric["VUS-PR"], "PR-AUC_no_post": no_post}
    row = dict(cache[key])
    if threshold is None:
        row.update({metric: np.nan for metric in METRICS if metric not in row})
        return row
    normal = keep & ~labels
    detected = keep & alerts
    positives = keep & labels
    tp = (detected & positives).sum()
    row.update({
        "Precision": ratio(tp, detected.sum()), "Recall": ratio(tp, positives.sum()),
        "F1": ratio(2 * tp, detected.sum() + positives.sum()),
        "Event Recall": ratio(sum(alerts[event.start:event.stop].any() for event in events), len(events)),
        "FPR": ratio((alerts & normal).sum(), normal.sum()),
    })
    for name in regions:
        domain = normal & regions[name]
        row[f"FPR_{name}"] = ratio((alerts & domain).sum(), domain.sum())
    return row


def curve_values(score, event, median, wmax, *, signed=False):
    offsets = np.arange(-10, 2 * wmax + 1)
    values = np.full(len(offsets), np.nan)
    positions = event.stop + offsets
    valid = (positions >= 0) & (positions < len(score))
    if np.isfinite(median) and (median != 0 if signed else median > 0):
        values[valid] = score[positions[valid]] / median
    return values


def recovery(event, alerts, clean, wmax):
    """Return first subthreshold offset, censoring at 2W, a new event, or the series end."""
    if alerts is None:
        return np.nan, 0, "threshold_unavailable"
    stop = min(len(alerts), event.stop + 2 * wmax + 1)
    observed = 0
    for position in range(event.stop, stop):
        if not clean[position]:
            break
        observed += 1
        if not alerts[position]:
            return position - event.stop, observed, "recovered"
    return np.nan, observed, "censored"


def partition_for(dataset, model, window, seed, results_root):
    return results_root / "scores" / dataset / model / f"w{window}" / f"seed{seed}.parquet"


def aggregation_windows(options, interval):
    settings = options.get("aggregation", {})
    minimum = settings.get("min_steps", 4)
    primary = settings.get("horizon", "2h")
    sensitivity = settings.get("sensitivity_horizons", ())
    if type(minimum) is not int or not 1 <= minimum <= MAX_WINDOW:
        raise ValueError(f"aggregation min_steps must be between 1 and {MAX_WINDOW}")
    windows = {"point": 1}
    for method in ("window_mean", "ewma"):
        windows[method] = max(minimum, window_steps(primary, interval))
        for horizon in sensitivity:
            windows[f"{method}_{horizon}"] = window_steps(horizon, interval)
    return windows


def aggregate_for_interval(raw, options, interval):
    windows = aggregation_windows(options, interval)
    frames = {window: aggregate_scores(raw, window) for window in set(windows.values())}
    scores = pd.DataFrame({name: frames[window][name if name in AGGREGATIONS else name.rsplit("_", 1)[0]]
                           for name, window in windows.items()})
    return scores, windows


def normal_train(series):
    return series.frame.value.to_numpy()[(series.splits == "train") & (series.labels == 0)]


def zero_train_variance(values):
    # A constant nonzero series can accrue roundoff when computing its mean.
    return values.min() == values.max() or values.std() == 0.0


def evaluation_inputs(folder):
    for sid, entry in manifest_entries(folder).items():
        yield sid, entry, load_series(folder / "series" / f"{safe_name(sid)}.csv")


def read_events(folder):
    frame = pd.read_csv(folder / "events.csv", keep_default_na=False, dtype={"event_id": str})
    return {sid: tuple(group.itertuples(index=False)) for sid, group in frame.groupby("series_id")}


def aligned_raw(record, dataset, sid, series):
    if not pd.DatetimeIndex(record.timestamp).as_unit("ns").equals(series.timestamps.as_unit("ns")):
        raise ValueError(f"{dataset}/{sid}: raw score timestamps differ from contract")
    return record.raw.to_numpy()


def model_records(dataset, model, horizons, latent, seeds, results_root, inputs):
    by_series = {sid: candidate_windows(horizons, float(entry["interval_minutes"]), latent)
                 for sid, (entry, _) in inputs.items()}
    for window in sorted({w for windows in by_series.values() for w in windows.values()}):
        for seed in seeds:
            raw = pd.read_parquet(partition_for(dataset, model, window, seed, results_root))
            expected = {sid for sid, windows in by_series.items() if window in windows.values()}
            groups = raw.groupby("series_id", sort=True)
            if not expected.issubset(groups.groups):
                raise ValueError(f"{dataset}/{model}/W{window}/seed{seed}: missing {sorted(expected - set(groups.groups))}")
            for sid in sorted(expected):
                series = inputs[sid][1]
                matching = [h for h, steps in by_series[sid].items() if steps == window]
                values = aligned_raw(groups.get_group(sid), dataset, sid, series)
                yield sid, matching, window, seed, values


def evaluate_model(task):
    dataset, model, horizons, latent, seeds, data_root, results_root, options = task
    folder = data_root / dataset
    inputs = {sid: (entry, series) for sid, entry, series in evaluation_inputs(folder)
              if not zero_train_variance(normal_train(series))}
    records = model_records(dataset, model, horizons, latent, seeds, results_root, inputs)
    return evaluate_records(dataset, model, options, inputs, read_events(folder), records)


def evaluate_records(dataset, model, options, inputs, events_by_series, records):
    metrics, thresholds, detections, recoveries, echoes = [], [], [], [], []
    curves = defaultdict(list)
    series_cache = {}
    for sid, model_horizons, window, seed, raw in records:
        entry, series = inputs[sid]
        interval = float(entry["interval_minutes"])
        source = entry.get("source", sid) if dataset.startswith("synth_") else sid
        if sid not in series_cache:
            wmax = window_steps("24h", interval)
            test = series.splits == "test"
            rows = np.arange(len(test))
            limit = int(entry.get("development_stop", len(test))) if dataset == "synth_dev" else len(test)
            test_selected = test & (rows < limit)
            events = events_by_series.get(sid, ())
            test_events = tuple(event for event in events if test_selected[event.start])
            if any(not test_selected[event.stop - 1] for event in test_events):
                raise ValueError(f"{dataset}/{sid}: event crosses evaluation boundary")
            regions = alert_regions(series, events, wmax)
            exact_echoes = exact_echo_regions(series, test_events) if options.get("e0_diagnostics") else {}
            if options.get("normal_peak"):
                exact_echoes.update(peak_hours(series))
                if dataset == "real_nab" and sid in ("ec2_cpu_utilization_24ae8d", "ec2_cpu_utilization_c6585a"):
                    exact_echoes.update(short_normal_excursions(series))
            series_cache[sid] = wmax, test, test_selected, regions, exact_echoes, test_events
        wmax, test, test_selected, regions, exact_echoes, test_events = series_cache[sid]
        aggregated, aggregation_steps = aggregate_for_interval(raw, options, interval)
        cutoffs = fit_thresholds(aggregated, series, post_window=wmax)
        point_counts = threshold_points(aggregated, series, wmax).count()
        medians = aggregated.loc[(series.splits == "val") & (series.labels == 0)].median()
        for aggregation, steps in aggregation_steps.items():
            threshold = cutoffs[aggregation]
            score = aggregated[aggregation].to_numpy()
            finite = np.isfinite(score)
            if not (finite & test_selected).any():
                raise ValueError(f"{dataset}/{sid}/{model}: no finite test scores")
            alerts = score >= threshold if threshold is not None else None
            search_cache = {}
            common = dict(dataset=dataset, model=model, window=window, seed=seed, aggregation=aggregation,
                          aggregation_window=steps,
                          series_id=sid, source=source, interval=interval)
            for horizon in model_horizons:
                thresholds.append(dict(common, horizon=horizon, threshold=threshold,
                                       n_val=int(point_counts[aggregation]),
                                       status="fitted" if threshold is not None else "fewer_than_50",
                                       test_rows=int(test_selected.sum()),
                                       scored_rows=int((test_selected & finite).sum())))
            for scope, scope_events in scopes_for(test_events):
                positive = indexed_positive(len(score), scope_events)
                keep = test_selected & finite & ((series.labels == 0) | positive)
                row = range_metrics(score, positive, keep, threshold, alerts, scope_events, regions,
                                    options["vus_window"], search_cache)
                for horizon in model_horizons:
                    metrics.append(dict(common, horizon=horizon, scope=scope, events=len(scope_events), **row))
            for event in test_events:
                event_info = dict(event_id=event.event_id, anomaly_type=event.anomaly_type,
                                  subtype=event.subtype, start=event.start, stop=event.stop)
                detected = int(alerts[event.start:event.stop].any()) if alerts is not None else None
                recovery_steps, followup, status = recovery(event, alerts, finite & (series.labels == 0), wmax)
                trajectory = curve_values(score, event, medians[aggregation], wmax,
                                          signed=options.get("signed_curves", False))
                for horizon in model_horizons:
                    detections.append(dict(common, horizon=horizon, **event_info, detected=detected))
                    recoveries.append(dict(common, horizon=horizon, **event_info, recovery_steps=recovery_steps,
                                           observed_steps=followup, status=status))
                    for scope in ("overall", f"type:{event.anomaly_type}"):
                        for curve_interval in ("all", str(interval)):
                            curves[horizon, aggregation, scope, curve_interval].append(trajectory)
            for horizon in model_horizons:
                for name, region in {**regions, **exact_echoes}.items():
                    mask = test & finite & region
                    echoes.append(dict(common, horizon=horizon, region=name, points=int(mask.sum()),
                                       alerts=int((mask & alerts).sum()) if alerts is not None else None))
    curve_rows = []
    for (horizon, aggregation, scope, interval), trajectories in sorted(curves.items()):
        length = max(map(len, trajectories))
        data = np.vstack([np.pad(row, (0, length - len(row)), constant_values=np.nan) for row in trajectories])
        for offset, column in enumerate(data.T, start=-10):
            finite = column[np.isfinite(column)]
            curve_rows.append(dict(dataset=dataset, model=model, horizon=horizon, aggregation=aggregation,
                                   scope=scope, interval=interval, offset=offset, event_seed_count=len(finite),
                                   median_score=float(np.median(finite)) if len(finite) else np.nan))
    return metrics, thresholds, detections, recoveries, echoes, curve_rows


def csv_write(frame, path):
    atomic_write(path, lambda tmp: frame.to_csv(tmp, index=False, lineterminator="\n"))


def bootstrap_means(grouped, samples, seed):
    valid = np.isfinite(grouped)
    values = np.nan_to_num(grouped)
    counts = valid.sum(axis=0)
    metrics = grouped.shape[1]
    estimates = np.divide(values.sum(axis=0), counts, out=np.full(metrics, np.nan), where=counts > 0)
    indices = np.random.default_rng(seed).integers(0, len(grouped), size=(samples, len(grouped)))
    sample_count = valid[indices].sum(axis=1)
    means = np.divide(values[indices].sum(axis=1), sample_count,
                      out=np.full((samples, metrics), np.nan), where=sample_count > 0)
    bounds = np.full((2, metrics), np.nan)
    bounded = counts > 1
    if bounded.any():
        bounds[:, bounded] = np.nanquantile(means[:, bounded], [0.025, 0.975], axis=0)
    return estimates, bounds, counts


def cluster_summary(frame, samples, seed):
    """Macro-average seed/series means within each independent bootstrap unit."""
    grouped = frame.groupby("source", sort=True)[list(METRICS)].mean().to_numpy()
    return bootstrap_means(grouped, samples, seed)


def summarize(frame, samples, seed):
    frame = pd.concat([frame.assign(interval="all"), frame], ignore_index=True)
    rows = []
    for key, group in frame.groupby(SUMMARY_KEYS, sort=True):
        values, bounds, counts = cluster_summary(group, samples, seed)
        events = group[["series_id", "events"]].drop_duplicates()["events"].sum()
        for i, metric in enumerate(METRICS):
            rows.append(dict(zip(SUMMARY_KEYS, key), metric=metric, estimate=values[i],
                             ci_low=bounds[0, i], ci_high=bounds[1, i], units=int(counts[i]),
                             series=group["series_id"].nunique(), events=int(events)))
    return pd.DataFrame(rows)


def select_windows(metrics, config, data_root):
    intervals = sorted({float(entry["interval_minutes"]) for entry in
                        manifest_entries(data_root / "synth_dev").values()})
    configured_seeds = sorted(config.get("seeds", (0, 1, 2)))
    if len(configured_seeds) != 3:
        raise ValueError("E0 window selection requires exactly three seeds")
    frame = metrics[(metrics.dataset == "synth_dev") & metrics.model.isin(LEARNED_MODELS) &
                    metrics.scope.isin(W_TARGETS) & metrics.aggregation.eq("point")]
    group_keys = ["model", "horizon", "seed"]
    cells = frame.groupby([*group_keys, "scope", "source"])["PR-AUC"].mean()
    cells = cells.groupby(level=[0, 1, 2, 3]).mean()
    seeds = cells.groupby(level=[0, 1, 2]).agg(["mean", "count"])
    rows, seed_tables = [], []
    for spec in config["models"]:
        model, base, _, latent, horizons = model_spec(spec, config.get("horizons", HORIZONS))
        if base not in LEARNED_MODELS or model not in LEARNED_MODELS:
            continue
        invalid = {h: [i for i in intervals if h not in candidate_windows((h,), i, latent)] for h in horizons}
        valid = [h for h in HORIZONS if h in invalid and not invalid[h]]
        if not valid:
            raise ValueError(f"{model}: no W candidate covers every development interval")
        index = pd.MultiIndex.from_product([[model], valid, configured_seeds], names=group_keys)
        candidate_seeds = seeds.reindex(index)
        if not candidate_seeds["count"].eq(len(W_TARGETS)).all():
            raise ValueError(f"{model}: a valid W candidate is missing one or more fixed PR-AUC cells")
        seed_tables.append(candidate_seeds.reset_index())
        records = candidate_seeds.groupby(level="horizon")["mean"].agg(["mean", "std"]).reindex(valid)
        best = records["mean"].idxmax()
        gaps = records.at[best, "mean"] - records["mean"]
        near_best = gaps <= records.at[best, "std"]
        choice = near_best[near_best].index[0]
        for h in HORIZONS:
            if h not in invalid:
                continue
            eligible = not invalid[h]
            rows.append(dict(model=model, horizon=h, mean=records.at[h, "mean"] if eligible else np.nan,
                             seed_sd=records.at[h, "std"] if eligible else np.nan, best=best,
                             gap_to_best=gaps[h] if eligible else np.nan,
                             within_best_seed_sd=bool(near_best.get(h, False)), selected=h == choice,
                             status="eligible" if eligible else "invalid_compression",
                             invalid_intervals_minutes=",".join(f"{i:g}" for i in invalid[h])))
    return pd.DataFrame(rows), pd.concat(seed_tables, ignore_index=True)


def compare_eda_baselines(per_series, reference_path):
    reference = pd.read_csv(reference_path).query("stage == 'dev_selected'")
    legacy = reference.set_index(["source", "subtype", "detector"])
    baselines = per_series.query("aggregation == 'point' and horizon == '2h'").copy()
    baselines = baselines[baselines.model.isin(("persistence", "moving_average", "calendar_median")) &
                          baselines.scope.str.startswith("subtype:")]
    baselines["subtype"] = baselines.scope.str.split("/", n=1).str[-1]
    values = baselines.groupby(["source", "subtype", "model"])[["PR-AUC", "Event Recall"]].mean()
    rows = []
    for (src, subtype), group in values.groupby(level=[0, 1]):
        if subtype not in ("global_spike", "day_profile_swap", "peak_missing", "offpeak_peak"):
            continue
        models = group.droplevel([0, 1])
        point = subtype == "global_spike"
        primary = "moving_average" if point else "calendar_median"
        eda_name = "calendar_scaled" if subtype == "offpeak_peak" else primary
        controls = ["persistence"] if point else ["persistence", "moving_average"]
        eda_controls = ["difference"] if point else ["difference", "moving_average"]
        current = models.loc[primary]
        control = models.loc[controls].max()
        old = legacy.loc[(src, subtype, eda_name)]
        old_control = legacy.loc[[(src, subtype, name) for name in eda_controls]].max()
        rows.append(dict(source=src, subtype=subtype, baseline=primary, eda_baseline=eda_name,
                         pr_auc=current["PR-AUC"], eda_pr_auc=old.pr_auc,
                         control_pr_auc=control["PR-AUC"], eda_control_pr_auc=old_control.pr_auc,
                         event_recall=current["Event Recall"], eda_event_recall=old.event_recall,
                         control_event_recall=control["Event Recall"], eda_control_event_recall=old_control.event_recall,
                         same_pr_direction=(current["PR-AUC"] >= control["PR-AUC"]) == (old.pr_auc >= old_control.pr_auc),
                         same_er_direction=(current["Event Recall"] >= control["Event Recall"]) ==
                         (old.event_recall >= old_control.event_recall)))
    return pd.DataFrame(rows)


def metadata_rows(paths, expected):
    for path in sorted(paths):
        for group in json.loads(path.read_text())["groups"]:
            if group["signature"] not in expected[path]:
                continue
            settings = group["settings"]
            yield dict(fit_group=group["fit_group"], model=group["base_model"], window=settings["window"],
                       seed=settings["seed"], device=group["device"], seconds=group["seconds"],
                       best_epoch=group["best_epoch"], train_windows=group["train_windows"],
                       train_batch_size=group["train_batch_size"], updates_per_epoch=group["updates_per_epoch"],
                       initial_train_loss=group["initial_train_loss"], best_train_loss=group["best_train_loss"],
                       val_windows=group["val_windows"], min_best_epoch=settings["min_best_epoch"],
                       epochs=len(group["history"]), last_reason=group["stop_reason"],
                       initial_val_loss=group["initial_val_loss"], untrained=group["untrained"],
                       val_loss=group["history"][group["best_epoch"] - 1]["val_loss"] if group["best_epoch"] else None), group


def write_fit_diagnostics(config, data_root, results_root, out, selected):
    jobs, _, _ = jobs_for(config, data_root, results_root)
    scores, fit_only = defaultdict(set), defaultdict(set)
    for job in jobs:
        if job.base not in LEARNED_MODELS:
            continue
        for part in job.parts:
            expected = fit_only if job.fit_only else scores
            expected[part.output.with_suffix(".json")].add(signature(part_metadata(job, part)))
    score_groups = list(metadata_rows(scores, scores))
    fits = pd.DataFrame([row for row, _ in score_groups])
    paired = fits[~fits.untrained].merge(fits[fits.untrained], on=["fit_group", "model", "window", "seed", "device"],
                                        suffixes=("", "_control"), validate="one_to_one")
    paired["improved"] = paired.val_loss < paired.initial_val_loss_control
    paired["same_initial"] = paired.initial_val_loss == paired.initial_val_loss_control
    paired["same_initial_train"] = paired.initial_train_loss == paired.initial_train_loss_control
    paired["train_loss_ratio"] = paired.best_train_loss / paired.initial_train_loss
    paired["undertraining_suspected"] = paired.train_loss_ratio >= .9
    paired["validation_loss"] = np.where(paired.model.isin(RECONSTRUCTION), "masked_window_mse", "endpoint_mse")
    if selected is not None:
        model_horizons = selected.loc[selected.selected].set_index("model").horizon.to_dict()
        intervals = {entry["fit_group"]: float(entry["interval_minutes"]) for entry in
                     manifest_entries(data_root / "synth_dev").values()}
        paired["selected_window"] = [window == window_steps(model_horizons[model], intervals[group])
                                     for model, group, window in zip(paired.model, paired.fit_group, paired.window)]
    csv_write(paired, out / "learned_vs_random.csv")
    history = []
    for row, group in score_groups:
        if row["untrained"]:
            continue
        key = {name: row[name] for name in ("fit_group", "model", "window", "seed", "best_epoch")}
        history.extend(dict(key, **epoch) for epoch in group["history"])
    csv_write(pd.DataFrame(history), out / "learned_loss_curves.csv")
    microsoft, curves = [], []
    for row, group in metadata_rows(fit_only, fit_only):
        row["series_id"] = row["fit_group"].split("/", 1)[1]
        microsoft.append(row)
        curves.extend(dict(series_id=row["series_id"], model=row["model"], window=row["window"],
                           min_best_epoch=row["min_best_epoch"], best_epoch=row["best_epoch"], **epoch)
                      for epoch in group["history"])
    fits = pd.DataFrame(microsoft)
    curve_frame = pd.DataFrame(curves)
    csv_write(fits, out / "microsoft_fit.csv")
    csv_write(curve_frame, out / "microsoft_learning_curves.csv")
    plot_learning_curves(fits, curve_frame, results_root / "curves" / "e0_app1-05_learning.png")


def plot_point_recovery(curves, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = curves[(curves.interval == "30.0") & (curves.scope == "type:Point") &
                  (curves.horizon == "12h") & curves.model.isin(("moving_average", "lstm", "lstm_ae", "context_lstm"))]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained", sharey=True)
    names = {"point": "Point", "window_mean": "Trailing mean", "ewma": "EWMA"}
    for aggregation, ax in zip(AGGREGATIONS, axes):
        for model, curve in data[data.aggregation == aggregation].groupby("model"):
            ax.plot(curve.offset, curve.median_score, label=model)
        ax.axvline(0, color="black", linewidth=1, linestyle="--", alpha=.6)
        ax.axhline(1, color="grey", linewidth=1, alpha=.6)
        ax.set_title(names[aggregation])
        ax.set_yscale("symlog", linthresh=1)
        ax.set_xlim(-10, 96)
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
    fig.suptitle("nyc_taxi · model W=24 · common aggregation W=4")
    axes[1].set_xlabel("30-minute steps from event end")
    fig.supylabel("Score / median normal validation score")
    atomic_write(path, lambda tmp: fig.savefig(tmp, format="png", dpi=150))
    plt.close(fig)


def plot_learning_curves(fits, curves, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = curves[curves.series_id == "app1-05"]
    fit_data = fits[fits.series_id == "app1-05"]
    windows = sorted(data.window.unique())
    fig, axes = plt.subplots(len(LEARNED_MODELS), len(windows), figsize=(10, 11), layout="constrained")
    for model, row in zip(LEARNED_MODELS, axes):
        for window, ax in zip(windows, row):
            curve = data[(data.model == model) & (data.window == window)]
            checkpoints = fit_data[(fit_data.model == model) & (fit_data.window == window)]
            if curve.empty:
                ax.text(.5, .5, "W must exceed latent size", ha="center", va="center", transform=ax.transAxes)
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                selected = checkpoints.iloc[0]
                ax.plot(curve.epoch, curve.val_loss, color="#2563a6")
                ax.scatter(selected.best_epoch, selected.val_loss, color="#d85727", s=26, zorder=3)
            ax.set_title(f"{model} · W={window}", loc="left", fontsize=9)
            ax.grid(alpha=.2)
            ax.tick_params(labelsize=8)
    fig.suptitle("app1-05 · validation loss and selected checkpoints", fontsize=14)
    axes[-1, 1].set_xlabel("Epoch")
    fig.supylabel("Validation MSE")
    atomic_write(path, lambda tmp: fig.savefig(tmp, format="png", dpi=140))
    plt.close(fig)


def gate_views(metrics, data_root):
    entries = manifest_entries(data_root / "synth_eval")
    passed = [sid for sid, entry in entries.items() if entry.get("type_gate_passed") is True]
    gated = metrics[metrics.dataset.eq("synth_eval") & metrics.series_id.isin(passed)].copy()
    gated["scope"] = "gate/" + gated.scope
    core = gated[gated.scope.eq("gate/type:Collective") & ~gated.series_id.str.endswith("__seasonal_removal")]
    return pd.concat([metrics, gated, core.assign(scope="gate/type:Collective_core")], ignore_index=True)


def paired_rows(left, right, selectors, samples, seed):
    columns = ["PR-AUC"]
    paired = left.merge(right[PAIR_INDEX + columns], on=PAIR_INDEX, suffixes=("_left", "_right"),
                        validate="one_to_one").dropna(subset=["PR-AUC_left", "PR-AUC_right"])
    paired["difference"] = paired["PR-AUC_left"] - paired["PR-AUC_right"]
    for (dataset, scope), data in paired.groupby(["dataset", "scope"], sort=True):
        measures = ["PR-AUC_left", "PR-AUC_right", "difference"]
        grouped = data.groupby("source", sort=True)[measures].mean().to_numpy()
        means, bounds, counts = bootstrap_means(grouped, samples, seed)
        per_seed = data.groupby(["seed", "source"], sort=True).difference.mean().groupby(level=0).mean()
        yield dict(selectors, dataset=dataset, scope=scope, left_pr_auc=means[0], right_pr_auc=means[1],
                   delta_pr_auc=means[2], delta_ci_low=bounds[0, 2], delta_ci_high=bounds[1, 2],
                   delta_seed_sd=per_seed.std(), seed0=per_seed.get(0), seed1=per_seed.get(1), seed2=per_seed.get(2),
                   units=int(counts[2]), series=data.series_id.nunique())


def learning_pairs(frame, samples, seed):
    rows = []
    controls = frame[frame.model.str.endswith("_untrained")]
    for (model, horizon, aggregation), right in controls.groupby(["model", "horizon", "aggregation"], sort=True):
        trained = model.removesuffix("_untrained")
        left = frame[frame.model.eq(trained) & frame.horizon.eq(horizon) & frame.aggregation.eq(aggregation)]
        rows.extend(paired_rows(left, right, dict(model=trained, horizon=horizon, aggregation=aggregation), samples, seed))
    return pd.DataFrame(rows)


def plan_contrasts(experiment, frame, samples, seed):
    pairs = []
    if experiment == "e1":
        pairs = [((model, horizon, "point"), ("moving_average", "2h", "point"))
                 for model, horizon in (("mlp", "24h"), ("rnn", "12h"), ("lstm", "24h"))]
    elif experiment == "e2":
        for l_window, ae_window in (("12h", "12h"), ("24h", "24h"), ("24h", "12h")):
            pairs.extend((("lstm_ae", ae_window, agg), ("lstm", l_window, agg))
                         for agg in ("point", "window_mean"))
        pairs.extend(((model, w, "window_mean"), (model, w, "point"))
                     for model in ("lstm", "lstm_ae") for w in ("12h", "24h"))
    elif experiment == "e3":
        contexts = ("context_lstm", "context_lstm_calendar", "context_lstm_lags")
        pairs = [((model, "24h", "point"), (baseline, horizon, "point"))
                 for model in contexts for baseline, horizon in (("lstm", "24h"), ("calendar_median", "2h"))]
        pairs.extend((("context_lstm", "24h", "point"), (model, "24h", "point")) for model in contexts[1:])
    rows = []
    for left_key, right_key in pairs:
        model, horizon, aggregation = left_key
        left = frame[frame.model.eq(model) & frame.horizon.eq(horizon) & frame.aggregation.eq(aggregation)]
        model, horizon, aggregation = right_key
        right = frame[frame.model.eq(model) & frame.horizon.eq(horizon) & frame.aggregation.eq(aggregation)]
        if model in ("moving_average", "calendar_median"):
            right = pd.concat([right.assign(seed=k) for k in sorted(left.seed.unique())], ignore_index=True)
        rows.extend(paired_rows(left, right, dict(left="/".join(left_key), right="/".join(right_key)), samples, seed))
    return pd.DataFrame(rows)


def point_strength(detections, data_root):
    labels = []
    for dataset in sorted(detections.dataset.unique()):
        events = pd.read_csv(data_root / dataset / "events.csv", keep_default_na=False, dtype={"event_id": str})
        events = events[events.anomaly_type.eq("Point")].assign(dataset=dataset)
        events["strength"] = events.params.map(lambda text: json.loads(text or "{}").get("strength"))
        labels.append(events[["dataset", "series_id", "event_id", "strength"]])
    names = ["dataset", "model", "horizon", "aggregation", "seed"]
    merged = detections[detections.anomaly_type.eq("Point")].merge(pd.concat(labels),
                        on=["dataset", "series_id", "event_id"], validate="many_to_one")
    rows = []
    for key, frame in merged.groupby(names, sort=True):
        strengths = sorted({2.5, 4.0, 6.0, *frame.strength.dropna().astype(float)})
        for strength in [*strengths, "unknown"]:
            slice_ = frame[frame.strength.isna() if strength == "unknown" else frame.strength.eq(strength)]
            available = int(slice_.detected.count())
            alerts = int(slice_.detected.sum())
            rows.append(dict(zip(names, key), strength_sigma=strength, events=len(slice_), available=available,
                             detected=alerts, event_recall=ratio(alerts, available)))
    return pd.DataFrame(rows)


def real_collective_overlap(detections, data_root):
    event_spans = []
    for dataset in ("real_nab", "real_microsoft"):
        folder = data_root / dataset
        entries = manifest_entries(folder)
        events = pd.read_csv(folder / "events.csv", keep_default_na=False, dtype={"event_id": str})
        real = detections[detections.dataset.eq(dataset) & detections.anomaly_type.eq("Collective")]
        for sid, group in real[["series_id", "event_id", "start", "stop"]].drop_duplicates().groupby("series_id"):
            times = load_series(folder / "series" / f"{sid}.csv").timestamps
            edge = events[events.series_id.eq(sid)].set_index("event_id").params
            step = pd.Timedelta(minutes=entries[sid]["interval_minutes"])
            for event in group.itertuples(index=False):
                event_spans.append(dict(dataset=dataset, series_id=sid, event_id=event.event_id,
                                        time_start=times[event.start], time_stop=times[event.stop - 1] + step,
                                        edge=bool(json.loads(edge[event.event_id]).get("series_edge", False))))
    spans = pd.DataFrame(event_spans)
    rows = []
    identity = ["dataset", "series_id", "event_id"]
    for exclude_edge in (False, True):
        eligible = spans[~spans.edge] if exclude_edge else spans
        groups = []
        for dataset, group in eligible.groupby("dataset", sort=True):
            end, number = None, 0
            for event in group.sort_values(["time_start", "time_stop", "series_id", "event_id"]).itertuples(index=False):
                if end is None or event.time_start >= end:
                    number += 1
                    end = event.time_stop
                else:
                    end = max(end, event.time_stop)
                groups.append(dict(dataset=dataset, series_id=event.series_id, event_id=event.event_id, overlap_group=number))
        eligible_hits = detections.merge(pd.DataFrame(groups), on=identity, validate="many_to_one")
        keys = ["dataset", "model", "horizon", "aggregation", "seed"]
        for key, frame in eligible_hits.groupby(keys, sort=True):
            hits = frame.groupby("overlap_group").detected.agg(["max", "size", "count"])
            complete = hits[hits["size"].eq(hits["count"])]
            rows.append(dict(zip(keys, key), exclude_series_edge=exclude_edge, events=len(frame),
                             groups=len(hits), groups_all_scored=len(complete), groups_any_scored=int(hits["max"].count()),
                             groups_detected=int(hits["max"].sum()), event_recall=ratio(hits["max"].sum(), hits["max"].count()),
                             event_recall_all_scored=ratio(complete["max"].sum(), len(complete))))
    return pd.DataFrame(rows)


def window_coverage(config, data_root):
    rows = []
    for dataset in config["datasets"]:
        dataset = dataset if isinstance(dataset, str) else dataset["id"]
        entries = {sid: entry for sid, entry, series in evaluation_inputs(data_root / dataset)
                   if not zero_train_variance(normal_train(series))}
        intervals = pd.Series([float(entry["interval_minutes"]) for entry in entries.values()]).value_counts()
        for spec in config["models"]:
            model, _, _, latent, horizons = model_spec(spec, config.get("horizons", HORIZONS))
            for interval, count in intervals.sort_index().items():
                valid = candidate_windows(horizons, interval, latent)
                for horizon in horizons:
                    window = window_steps(horizon, interval)
                    duration = window * interval / 60
                    rows.append(dict(dataset=dataset, model=model, horizon=horizon, interval=interval,
                                     series=int(count), window=window, nominal_hours=duration, latent=latent,
                                     capped=duration < int(horizon[:-1]), eligible=horizon in valid,
                                     reason="window_not_larger_than_latent" if horizon not in valid else ""))
    return pd.DataFrame(rows)


def validation_fit_pairs(config, data_root, results_root, eligible_series):
    jobs, _, _ = jobs_for(config, data_root, results_root)
    by_file = defaultdict(set)
    for job in jobs:
        if job.base in LEARNED_MODELS:
            for part in job.parts:
                dataset = part.output.parents[2].name
                if any(member.series_id in eligible_series.get(dataset, ()) for member in part.members):
                    by_file[part.output.with_suffix(".json")].add(signature(part_metadata(job, part)))
    fits = []
    for path, expected in sorted(by_file.items()):
        for row, group in metadata_rows([path], {path: expected}):
            fits.append(dict(row, dataset=path.parents[2].name, model=group["model"].removesuffix("_untrained")))
    frame = pd.DataFrame(fits)
    key = ["dataset", "fit_group", "model", "window", "seed", "device"]
    paired = frame[~frame.untrained].merge(frame[frame.untrained][key + ["initial_val_loss"]], on=key,
                                          suffixes=("", "_control"), validate="one_to_one")
    paired["val_improved"] = paired.val_loss < paired.initial_val_loss_control
    paired["train_loss_ratio"] = paired.best_train_loss / paired.initial_train_loss
    return paired


def output_tables(config, data_root, results_root, frames):
    frames = dict(frames)
    out = results_root / "tables" / safe_name(config["experiment"])
    options = config.get("evaluation", {})
    samples, seed = options.get("bootstrap_samples", 1000), options.get("bootstrap_seed", 0)
    if options.get("plan_tables"):
        frames["per_series"] = gate_views(frames["per_series"], data_root)
    summary = summarize(frames["per_series"], samples, seed)
    pr = summary[(summary.interval == "all") & (summary.metric == "PR-AUC")].copy()
    pr["cell"] = [f"{p:.4f} [{a:.4f}, {b:.4f}]" if np.isfinite(a) else f"{p:.4f}"
                  if np.isfinite(p) else "" for p, a, b in zip(pr.estimate, pr.ci_low, pr.ci_high)]
    pr["column"] = pr.dataset + "/" + pr.scope
    wide = pr.pivot(index=["model", "horizon", "aggregation"], columns="column", values="cell").reset_index()
    det = frames.pop("detections")
    if options.get("plan_tables"):
        experiment = config["experiment"]
        metric_frame = frames["per_series"]
        learning = learning_pairs(metric_frame, samples, seed)
        csv_write(learning, out / "learned_vs_random.csv")
        contrasts = plan_contrasts(experiment, metric_frame, samples, seed)
        if not contrasts.empty:
            csv_write(contrasts, out / "paired_contrasts.csv")
        supplementary = summary[summary.metric.isin(["VUS-PR", "PR-AUC_no_post", "Event Recall", "FPR", *
                                                      (f"FPR_{region}" for region in FPR_REGIONS)])]
        csv_write(supplementary, out / "supplementary.csv")
        csv_write(window_coverage(config, data_root), out / "window_coverage.csv")
        if experiment in ("e1_e3", "e2_sweep"):
            eligible_series = metric_frame.groupby("dataset").series_id.agg(set).to_dict()
            fit_pairs = validation_fit_pairs(config, data_root, results_root, eligible_series)
            csv_write(fit_pairs, out / "validation_fits.csv")
            csv_write(fit_pairs[~fit_pairs.val_improved], out / "validation_non_improvement.csv")
            csv_write(learning[learning.delta_pr_auc.lt(0)].sort_values("delta_pr_auc", kind="stable"),
                      out / "random_higher_pr_auc.csv")
            width = pr.ci_high - pr.ci_low
            csv_write(pr.assign(ci_width=width)[width.ge(.5)].sort_values("ci_width", ascending=False, kind="stable"),
                      out / "wide_pr_auc_intervals.csv")
        if experiment == "e1":
            csv_write(point_strength(det, data_root), out / "point_strength.csv")
        if experiment == "e2":
            csv_write(real_collective_overlap(det, data_root), out / "real_collective_overlap.csv")
    if not det.empty:
        det["variant"] = det.model + "/" + det.horizon + "/seed" + det.seed.astype(str) + "/" + det.aggregation
        identity = ["dataset", "series_id", "source", "event_id", "start", "stop", "anomaly_type", "subtype"]
        detection = det.set_index([*identity, "variant"]).detected.unstack().reset_index()
    else:
        detection = pd.DataFrame(columns=["dataset", "series_id", "event_id"])
    selected = None
    if options.get("select_windows", False):
        selected, seeds = select_windows(frames["per_series"], config, data_root)
        csv_write(selected, out / "w_selection.csv")
        csv_write(seeds, out / "w_selection_seeds.csv")
    if options.get("e0_diagnostics", False):
        csv_write(compare_eda_baselines(frames["per_series"], ROOT / "eda" / "synth" / "v2" / "dev_scores.csv"),
                  out / "baseline_reproduction.csv")
        write_fit_diagnostics(config, data_root, results_root, out, selected)
        plot_point_recovery(frames["curves"], results_root / "curves" / "e0_nyc_taxi_recovery.png")
    csv_write(frames.pop("curves"), results_root / "curves" / f"{config['experiment']}_event_scores.csv")
    for name, frame in {**frames, "summary": summary, "pr_auc": wide, "event_detection_matrix": detection}.items():
        csv_write(frame, out / f"{name}.csv")
    methods = {
        "typed_evaluation": "Exclude other types' positive rows. Include only series with target events in typed scopes.",
        "gate_scopes": "gate/ rows use synth_eval series marked type_gate_passed in the frozen manifest. The Collective_core row also omits the auxiliary seasonal_removal cases. Other scopes retain all scored series.",
        "paired_pr_auc": "Compare the same finite series and seed cells. Estimate and bootstrap the difference across equally weighted source/series units. Replicate a deterministic baseline across comparison seeds. Seed SD is the sample SD of the paired seed means.",
        "normal_peak": "Observed normal test observations in a weekday/clock slot with a train normal median at or above the 75th percentile of fitted slots. This region can overlap the post-event and echo masks.",
        "normal_short_spike": "For NAB 24ae8d and c6585a, contiguous one- or two-point normal test excursions above the normal-train 99th percentile.",
        "real_collective_overlap": "Merge intersecting intervals within each real dataset; stop time is the last observed event point plus one nominal interval. Any hit detects a group; report both any-scored and fully-scored denominators.",
        "vus": "Official vus opt, 250 thresholds; excluded positive rows shorten the typed VUS timeline.",
        "threshold": "Finite normal val scores excluding post-event rows, >=50, p99, score >= threshold.",
        "bootstrap": "Mean within each source (synthetic) or series (real), then equal-weight mean across units; seeds retained within units. No CI with one usable unit.",
        "echo": "First test row after event plus Wmax is post. Echo is event offsets +1 day or +1 week, each extended two hours in both directions; post > day > week. Echo diagnostics include full synth_dev normal tails.",
        "curves": "Offset 0 is event.stop (first row after exclusive event end); val normal median, including post-event normal rows. Zero median yields no normalized curve.",
        "aggregation": "Point is raw. Trailing mean and EWMA use common max(min_steps, ceil(horizon/interval)) capped at 96, independent of model W. Suffixed sensitivity aggregations use ceil(suffix horizon/interval) capped at 96. The effective step count is aggregation_window.",
        "aggregation_config": json.dumps({"horizon": "2h", "min_steps": 4, **options.get("aggregation", {})}, sort_keys=True),
        "W_selection": "Four fixed target scopes, point PR-AUC only, equal source weights within scope, then mean over three seeds. Shortest within the top candidate's sample seed SD (inclusive). A reconstruction candidate is ineligible if W <= latent at any development interval; its valid interval scores are still evaluated.",
        "calendar_median": "Absolute residual from normal train weekday x time median, divided by 1.4826 x normal train median absolute residual for the time slot. Zero/missing slot scale uses pooled train median absolute residual; if zero use normal train standard deviation (one normalized unit).",
        "training_batch": "Use min(128, max(16, ceil(sampled train windows/20))) for gradient updates. Validation and scoring retain their configured batch size.",
        "undertraining_suspected": "Best validation checkpoint train MSE divided by initialization train MSE, measured on the same sampled clean train windows with dropout off. Ratios >=0.9 flag possible undertraining; a zero initial and final loss has undefined ratio.",
    }
    csv_write(pd.DataFrame(methods.items(), columns=["topic", "definition"]), out / "methods.csv")


def evaluation_tasks(config, data_root, results_root):
    tasks = []
    options = {"vus_window": 100, **config.get("evaluation", {})}
    horizons = config.get("horizons", HORIZONS)
    seeds = config.get("seeds", (0, 1, 2))
    for spec in config["datasets"]:
        dataset_spec = {"id": spec} if isinstance(spec, str) else spec
        if dataset_spec.get("fit_only") or not dataset_spec.get("evaluate", True):
            continue
        dataset = dataset_spec["id"]
        for spec in config["models"]:
            model, base, _, latent, model_horizons = model_spec(spec, horizons)
            run_seeds = dataset_spec.get("seeds", seeds) if base in LEARNED_MODELS else seeds[:1]
            variants = (model, f"{model}_untrained") if base in LEARNED_MODELS and config.get("untrained") else (model,)
            for variant in variants:
                tasks.append((dataset, variant, model_horizons, latent, run_seeds, data_root, results_root, options))
    if not tasks:
        raise ValueError("there are no score-producing datasets")
    return tasks


def project_frames(frames, tasks):
    rows = [(dataset, model, horizon, seed)
            for dataset, model, horizons, _, seeds, *_ in tasks for horizon in horizons for seed in seeds]
    allowed = pd.DataFrame(rows, columns=["dataset", "model", "horizon", "seed"])
    projected = {}
    for name, frame in frames.items():
        keys = [key for key in allowed if key in frame]
        projected[name] = frame.merge(allowed[keys].drop_duplicates(), on=keys, validate="many_to_one")
    return projected


def evaluate_config(config, data_root, results_root, views=()):
    tasks = evaluation_tasks(config, data_root, results_root)
    view_tasks = []
    for view in views:
        requested = evaluation_tasks(view, data_root, results_root)
        for dataset, model, horizons, latent, seeds, _, _, options in requested:
            if not any(task[:2] == (dataset, model) and set(horizons).issubset(task[2]) and task[3] == latent
                       and set(seeds).issubset(task[4]) and task[7] == options for task in tasks):
                raise ValueError(f"the shared evaluation does not cover view {view['experiment']}: {dataset}/{model}")
        view_tasks.append((view, requested))
    options = config.get("evaluation", {})
    workers = min(options.get("workers", 4), len(tasks))
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
            collections = list(pool.map(evaluate_model, tasks))
    else:
        collections = [evaluate_model(task) for task in tasks]
    frames = {name: pd.DataFrame([row for bundle in collections for row in bundle[index]])
              for index, name in enumerate(FRAME_NAMES)}
    output_tables(config, data_root, results_root, frames)
    for view, requested in view_tasks:
        output_tables(view, data_root, results_root, project_frames(frames, requested))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--view", type=Path, action="append", default=[], help="project a covered experiment without rescoring")
    args = parser.parse_args()
    start = perf_counter()
    evaluate_config(read_config(args.config), args.data_root, args.results_root, tuple(map(read_config, args.view)))
    print(f"Evaluation finished in {perf_counter() - start:.3f}s")


if __name__ == "__main__":
    from scripts.evaluate import main

    main()
