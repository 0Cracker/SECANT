"""Reproduce the RQ2 score, amplitude-control, and rank-extension checks."""

import argparse
import hashlib
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from scripts.e4_combine import (
    development_selection, eligible_inputs, normalize, paired_comparisons, read_single_scores,
    select_single_rows,
)
from scripts.evaluate import (
    AGGREGATIONS, aligned_raw, csv_write, evaluate_records, gate_views, learning_pairs, model_records,
    paired_rows, partition_for, read_events, summarize,
)
from scripts.inject_sources import read_source
from src.data import load_series, prepare_series, window_ends
from src.models import LEARNED_MODELS, RECONSTRUCTION, baseline_scores
from src.run import (
    atomic_write, cached_series, checksum, jobs_for, part_metadata, read_config, safe_name, signature,
    train_val_bytes, window_steps, worker_init, write_json,
)
from src.train import WindowBatches, fit, learned_scores


DATASET = "synth_eval"
DATA = ROOT / "data" / "eval"
RESULTS = ROOT / "results"
OUTPUT = "rq2_robust"
FIT_HORIZONS = {"lstm_ae": "12h", "mlp_ae": "24h", "lstm": "24h"}
B_MODELS = ("lstm", "lstm_ae", "lstm_ae_fullwin", "mlp_ae", "segment_statistics")


@torch.inference_mode()
def reconstruction_scores(model, series, name, settings):
    """Return the endpoint and the mean squared error of the same trailing window."""
    if name not in RECONSTRUCTION:
        raise ValueError(f"{name} does not reconstruct its input")
    ends = window_ends(series, settings.window, reconstruction=True)
    ends = ends[series.splits[ends] != "train"]
    endpoint = np.full(len(series.values), np.nan)
    full_window = endpoint.copy()
    windows = WindowBatches(series, name, settings, fitting=False)
    model.eval()
    for batch in torch.as_tensor(ends, device=windows.device).split(settings.batch_size):
        inputs, target, context = windows.batch(batch)
        squared = (model(inputs, context) - target).square()
        indexes = batch.cpu().numpy()
        endpoint[indexes] = squared[:, -1].cpu().numpy()
        full_window[indexes] = squared.mean(dim=1).cpu().numpy()
    return endpoint, full_window


@lru_cache(maxsize=None)
def saved_partition(path):
    raw = pd.read_parquet(path).groupby("series_id", sort=False)
    meta = json.loads(path.with_suffix(".json").read_text())["groups"]
    return raw, {group["fit_group"]: group for group in meta}


def build_controls(inputs, events, folder):
    """Restore the original clean values only at listed amplitude-event coordinates."""
    controls, audit = {}, []
    sources = {}
    for sid, (entry, series) in sorted(inputs.items()):
        amplitude = tuple(event for event in events.get(sid, ()) if event.subtype == "amplitude_reduction")
        if not amplitude:
            continue
        name = entry["source"]
        if name not in sources:
            sources[name] = read_source(name)
        source = sources[name]
        if source.origin != entry["origin"] or source.minutes != entry["interval_minutes"]:
            raise ValueError(f"{sid}: source provenance differs from the manifest")
        timeline = pd.DatetimeIndex(source.frame.timestamp).as_unit("ns")
        if not series.timestamps.as_unit("ns").equals(timeline):
            raise ValueError(f"{sid}: original source timestamps differ")
        restored = np.zeros(len(timeline), dtype=bool)
        for event in amplitude:
            sl = slice(event.start, event.stop)
            if restored[sl].any() or not (series.splits[sl] == "test").all():
                raise ValueError(f"{sid}: overlapping amplitude events or an event outside test")
            if not (series.frame.event_id.iloc[sl].astype(str) == event.event_id).all():
                raise ValueError(f"{sid}: event rows differ from the contract")
            restored[sl] = True
        clean = source.frame.value.to_numpy()
        observed = series.frame.value.to_numpy()
        normal = series.labels == 0
        np.testing.assert_allclose(observed[normal], clean[normal], rtol=1e-13, atol=1e-13)
        frame = series.frame.copy()
        frame.loc[restored, "value"] = clean[restored]
        frame.loc[restored, ["label", "anomaly_type", "subtype", "event_id"]] = (0, "normal", "normal", 0)
        control = prepare_series(frame)
        assert (control.train_mean, control.train_std) == (series.train_mean, series.train_std)
        np.testing.assert_array_equal(control.values[~restored], series.values[~restored])
        path = folder / "controls" / f"{safe_name(sid)}.csv"
        # Copy all untouched rows as bytes, including the original CSV float spelling.
        original = DATA / DATASET / "series" / f"{safe_name(sid)}.csv"
        lines = original.read_bytes().splitlines(keepends=True)
        replacement = frame.loc[restored].to_csv(index=False, header=False).encode().splitlines(keepends=True)
        for row, line in zip(np.flatnonzero(restored), replacement, strict=True):
            lines[row + 1] = line
        payload = b"".join(lines)
        assert train_val_bytes(payload) == train_val_bytes(original.read_bytes())
        atomic_write(path, lambda tmp: tmp.write_bytes(payload))
        # Scoring reads the published control, so the round trip must preserve model inputs.
        np.testing.assert_array_equal(load_series(path).values, control.values)
        controls[sid] = path
        audit.append(dict(series_id=sid, source=name, origin=source.origin, events=len(amplitude),
                          restored_points=int(restored.sum()), changed_values=int((clean[restored] != observed[restored]).sum()),
                          train_val_sha256=checksum(train_val_bytes(payload))))
    return controls, pd.DataFrame(audit)


def full_name(job):
    suffix = "_untrained" if job.untrained else ""
    return f"{job.base}_fullwin{suffix}"


def fit_and_score(job, controls):
    if job.issue:
        raise ValueError(job.issue)
    part, = job.parts
    saved, groups = saved_partition(part.output)
    original = groups[job.group]
    planned = part_metadata(job, part)
    if original["signature"] != signature(planned):
        raise ValueError(f"original fit settings or data differ: {job.model}/{job.group}/{job.settings}")
    member = part.members[0]
    fitted = fit(cached_series(member.path, member.sha256), job.base, job.settings,
                 untrained=job.untrained, measure_initial=True)
    observed_history = [row["val_loss"] for row in fitted.history]
    original_history = [row["val_loss"] for row in original["history"]]
    history_exact = observed_history == original_history
    matched = fitted.best_epoch == original["best_epoch"]
    initial_match = fitted.initial_val_loss == original["initial_val_loss"]
    if len(observed_history) == len(original_history):
        max_val_delta = max((abs(a - b) for a, b in zip(observed_history, original_history)), default=0.0)
    else:
        max_val_delta = np.nan
    score_function = reconstruction_scores if job.base in RECONSTRUCTION else learned_scores
    frames, control_scores = [], []
    endpoint_delta = 0.0
    for member in part.members:
        sid = member.series_id
        series = cached_series(member.path, member.sha256)
        if job.base not in RECONSTRUCTION and sid not in controls:
            continue
        value = score_function(fitted.model, series, job.base, job.settings)
        endpoint = value[0] if job.base in RECONSTRUCTION else value
        previous = aligned_raw(saved.get_group(sid), DATASET, sid, series)
        np.testing.assert_array_equal(np.isfinite(endpoint), np.isfinite(previous))
        finite = np.isfinite(endpoint)
        endpoint_delta = max(endpoint_delta, float(np.max(np.abs(endpoint[finite] - previous[finite]))))
        if job.base in RECONSTRUCTION:
            frames.append(pd.DataFrame(dict(series_id=sid, timestamp=series.timestamps, raw=value[1])))
        if not job.untrained and sid in controls:
            control = load_series(controls[sid])
            counterfactual = score_function(fitted.model, control, job.base, job.settings)
            if job.base in RECONSTRUCTION:
                control_scores.append((sid, job.base, job.settings.seed, counterfactual[0]))
                if job.base == "lstm_ae":
                    control_scores.append((sid, full_name(job), job.settings.seed, counterfactual[1]))
            else:
                control_scores.append((sid, job.base, job.settings.seed, counterfactual))
    proof = dict(model=job.model, source=job.group, window=job.settings.window, seed=job.settings.seed,
                 device=job.settings.device, stored_best_epoch=original["best_epoch"], rerun_best_epoch=fitted.best_epoch,
                 best_epoch_exact=matched, stored_initial_val_loss=original["initial_val_loss"],
                 rerun_initial_val_loss=fitted.initial_val_loss, initial_val_loss_exact=initial_match,
                 stored_best_val_loss=(original_history[original["best_epoch"] - 1] if original["best_epoch"] else None),
                 rerun_best_val_loss=fitted.best_validation.get("val_loss"), val_loss_history_exact=history_exact,
                 val_loss_max_abs_delta=max_val_delta, raw_endpoint_exact=endpoint_delta == 0,
                 raw_endpoint_max_abs_delta=endpoint_delta)
    metadata = {**original, **{key: value for key, value in vars(fitted).items() if key not in ("model", "seconds")},
                "model": full_name(job), "score_definition": "mean_squared_error_of_trailing_input_window",
                "endpoint_partition": str(part.output.relative_to(RESULTS))}
    metadata.pop("seconds")
    metadata["signature"] = signature({**planned, "model": full_name(job), "score_definition": metadata["score_definition"]})
    return frames, control_scores, proof, metadata


def replay_fits(config, controls, output):
    config = {**config, "datasets": [DATASET],
              "models": [dict(id=name, horizons=[horizon]) for name, horizon in FIT_HORIZONS.items()]}
    jobs, cpus, mps = jobs_for(config, DATA, RESULTS)
    grouped_jobs = defaultdict(list)
    for job in jobs:
        part, = job.parts
        if job.base in RECONSTRUCTION or (not job.untrained and any(m.series_id in controls for m in part.members)):
            grouped_jobs[job.settings.device].append(job)
    partitions = defaultdict(list)
    clean_scores = {}
    proof = []
    context = mp.get_context("spawn")
    with (ProcessPoolExecutor(cpus, mp_context=context, initializer=worker_init) as cpu,
          ProcessPoolExecutor(max(1, mps), mp_context=context, initializer=worker_init) as gpu):
        futures = {}
        for device, pool in (("cpu", cpu), ("mps", gpu)):
            for job in sorted(grouped_jobs[device], key=lambda item: -item.settings.window):
                futures[pool.submit(fit_and_score, job, controls)] = job
        for future in as_completed(futures):
            job = futures[future]
            frames, scores, row, meta = future.result()
            proof.append(row)
            for sid, model, seed, raw in scores:
                clean_scores[sid, model, seed] = raw
            if frames:
                path = partition_for(DATASET, full_name(job), job.settings.window, job.settings.seed, output)
                partitions[path].append((frames, meta))
            print(f"Fit {len(proof)}/{len(futures)} {job.model}/{job.group}/seed{job.settings.seed}: "
                  f"epoch={row['best_epoch_exact']} initial={row['initial_val_loss_exact']} "
                  f"validation={row['val_loss_history_exact']} "
                  f"endpoint={row['raw_endpoint_exact']}", flush=True)
    audit = pd.DataFrame(proof).sort_values(["model", "source", "window", "seed"])
    csv_write(audit, output / "tables" / OUTPUT / "determinism.csv")
    for path, groups in sorted(partitions.items()):
        records = pd.concat([frame for frames, _ in groups for frame in frames], ignore_index=True)
        records = records.sort_values(["series_id", "timestamp"], ignore_index=True)
        atomic_write(path, lambda tmp: records.to_parquet(tmp, index=False))
        metadata = sorted((meta for _, meta in groups), key=lambda meta: meta["fit_group"])
        write_json(path.with_suffix(".json"), {"groups": metadata,
                                              "signature": signature(sorted(meta["signature"] for meta in metadata))})
    return clean_scores


def run_fits(output):
    config = read_config(ROOT / "configs" / "e2.yaml")
    folder = DATA / DATASET
    inputs = eligible_inputs(folder)
    scratch = output / "e5b"
    controls, audit = build_controls(inputs, read_events(folder), scratch)
    csv_write(audit, output / "tables" / OUTPUT / "control_audit.csv")
    clean_scores = replay_fits(config, controls, output)
    for sid, path in sorted(controls.items()):
        control = load_series(path)
        entry, _ = inputs[sid]
        window = window_steps("2h", entry["interval_minutes"])
        raw = baseline_scores("segment_statistics", control, window)
        for seed in config["seeds"]:
            clean_scores[sid, "segment_statistics", seed] = raw
    scored = pd.concat([
        pd.DataFrame(dict(series_id=sid, model=model, seed=seed, row=np.arange(len(raw)), control=raw))
        for (sid, model, seed), raw in sorted(clean_scores.items())
    ], ignore_index=True)
    atomic_write(scratch / "control_scores.parquet", lambda tmp: scored.to_parquet(tmp, index=False))


def run_a(config, inputs, events, output):
    options = {"vus_window": 100, **config["evaluation"]}
    options["aggregation"] = {key: value for key, value in options["aggregation"].items()
                              if key != "sensitivity_horizons"}
    samples, seed = options.get("bootstrap_samples", 1000), options.get("bootstrap_seed", 0)
    metrics, thresholds = [], []
    for base in ("lstm_ae", "mlp_ae"):
        for model in (f"{base}_fullwin", f"{base}_fullwin_untrained"):
            records = model_records(DATASET, model, (FIT_HORIZONS[base],), 8, config["seeds"], output, inputs)
            measures, cutoffs, *_ = evaluate_records(DATASET, model, options, inputs, events, records)
            metrics.extend(measures)
            thresholds.extend(cutoffs)
    fresh = gate_views(pd.DataFrame(metrics), DATA)
    previous = pd.read_csv(RESULTS / "tables" / "e2" / "per_series.csv")
    choices = {"lstm": ("12h", "24h"), "lstm_ae": ("12h",), "mlp_ae": ("24h",)}
    references = pd.concat([
        previous[previous.model.isin([model, f"{model}_untrained"]) & previous.horizon.isin(horizons)]
        for model, horizons in choices.items()
    ])
    references = references[references.dataset.eq(DATASET) & references.aggregation.isin(AGGREGATIONS)]
    frame = pd.concat([fresh, references], ignore_index=True)
    rows = []

    def compare(left_model, left_horizon, left_agg, right_model, right_horizon, right_agg):
        left = frame[frame.model.eq(left_model) & frame.horizon.eq(left_horizon) & frame.aggregation.eq(left_agg)]
        right = frame[frame.model.eq(right_model) & frame.horizon.eq(right_horizon) & frame.aggregation.eq(right_agg)]
        keys = dict(left=f"{left_model}/{left_horizon}/{left_agg}", right=f"{right_model}/{right_horizon}/{right_agg}")
        if len(left) != len(right):
            raise ValueError(f"unbalanced E2 pairing: {keys}")
        rows.extend(paired_rows(left, right, keys, samples, seed))

    for aggregation in AGGREGATIONS:
        for horizon in ("12h", "24h"):
            compare("lstm_ae_fullwin", "12h", aggregation, "lstm", horizon, "point")
            if aggregation != "point":
                compare("lstm_ae_fullwin", "12h", aggregation, "lstm", horizon, aggregation)
        for base in ("lstm_ae", "mlp_ae"):
            horizon = FIT_HORIZONS[base]
            compare(f"{base}_fullwin", horizon, aggregation, base, horizon, aggregation)

    out = output / "tables" / OUTPUT
    summary = summarize(frame, samples, seed)
    for name, table in {
        "a_per_series": fresh, "a_thresholds": pd.DataFrame(thresholds),
        "a_summary": summary[summary.interval.eq("all")],
        "a_paired_contrasts": pd.DataFrame(rows), "a_learned_vs_random": learning_pairs(frame, samples, seed),
    }.items():
        csv_write(table, out / f"{name}.csv")


def rate_rows(points, keys):
    result = points.groupby(keys, as_index=False, sort=True).agg(
        observations=("delta", "size"), median_delta=("delta", "median"),
        lower=("lower", "sum"), equal=("equal", "sum"), higher=("higher", "sum"),
    )
    for direction in ("lower", "equal", "higher"):
        result[f"{direction}_fraction"] = result[direction] / result.observations
    return result


def representative_figures(by_event, inputs, observations, raw_scores, clean_scores, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.e5_analysis import setup_plots

    setup_plots()
    candidates = by_event[by_event.model.str.contains("_ae")].groupby(
        ["series_id", "source", "event_id", "start", "stop"], as_index=False
    ).lower_fraction.mean()
    durations = candidates.stop - candidates.start
    candidates = candidates[durations.ge(durations.median())].sort_values(
        ["lower_fraction", "series_id", "start"], kind="stable")
    least = candidates.iloc[0]
    most = candidates[candidates.source.ne(least.source)].iloc[-1]
    selected = []
    for label, row in (("more_decreases", most), ("fewer_decreases", least)):
        sid, event_id, start, stop = row.series_id, row.event_id, row.start, row.stop
        entry, series = inputs[sid]
        original = load_series(output / "e5b" / "controls" / f"{safe_name(sid)}.csv")
        margin = max(3, min(12, (stop - start) // 4))
        domain = slice(max(0, start - margin), min(len(series.values), stop + margin))
        hours = (np.arange(domain.start, domain.stop) - start) * entry["interval_minutes"] / 60
        duration_hours = (stop - start) * entry["interval_minutes"] / 60
        fig, axes = plt.subplots(3, 2, figsize=(10, 7), sharex=True, layout="constrained")
        labels = ("관측값", "LSTM · 24시간", "LSTM-AE · 끝점", "LSTM-AE · 창 전체",
                  "MLP-AE · 끝점", "구간 통계 · 2시간")
        lines = [(original.frame.value.to_numpy(), series.frame.value.to_numpy())]
        lines.extend((clean_scores[sid, model, 0], raw_scores[sid, model, 0]) for model in B_MODELS)
        for ax, title, (before, after) in zip(axes.ravel(), labels, lines, strict=True):
            ax.axvspan(0, duration_hours, color="#d8e4ef", alpha=.55, linewidth=0)
            ax.plot(hours, before[domain], color="#176471", label="주입 전", linewidth=1.5)
            ax.plot(hours, after[domain], color="#bb522d", label="주입 후", linewidth=1.4, linestyle="--")
            ax.set_title(title, fontsize=10, loc="left")
            ax.set_ylabel("원래 단위" if title == labels[0] else "원점수", fontsize=9)
            ax.grid(axis="y", alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(loc="best", frameon=False, fontsize=9)
        fig.supxlabel("진폭 축소 시작 후 경과 시간 (시간)")
        fig.suptitle(f"{row.source}  ·  사건 {event_id}  ·  seed 0")
        path = output / "figures" / OUTPUT / f"b_{label}.png"
        atomic_write(path, lambda tmp: fig.savefig(tmp, format="png", dpi=170))
        plt.close(fig)
        chosen = observations[
            observations.series_id.eq(sid) & observations.event_id.eq(event_id) & observations.seed.eq(0)]
        selected.append(dict(figure=path.name, series_id=sid, source=row.source, event_id=event_id,
                             start=start, stop=stop, duration_hours=duration_hours,
                             pooled_ae_lower_fraction=row.lower_fraction,
                             **{model: float(group.lower.mean()) for model, group in chosen.groupby("model")}))
    return pd.DataFrame(selected)


def run_b(inputs, events, seeds, output):
    control_table = pd.read_parquet(output / "e5b" / "control_scores.parquet")
    control_scores = {(sid, model, seed): group.sort_values("row").control.to_numpy()
                      for (sid, model, seed), group in control_table.groupby(["series_id", "model", "seed"])}
    amp_inputs = {sid: inputs[sid] for sid in sorted(control_table.series_id.unique())}
    specs = {"lstm": "24h", "lstm_ae": "12h", "mlp_ae": "24h", "segment_statistics": "2h"}
    existing = read_single_scores(DATASET, amp_inputs, specs, seeds, RESULTS)
    originals = {(sid, model, seed): scores[model, seed if model in LEARNED_MODELS else seeds[0]][1]
                 for sid, scores in existing.items() for model in specs for seed in seeds}
    windows = {(sid, model): scores[model, seeds[0]][0] for sid, scores in existing.items() for model in specs}
    for sid, _, window, seed, raw in model_records(
            DATASET, "lstm_ae_fullwin", ("12h",), 8, seeds, output, amp_inputs):
        originals[sid, "lstm_ae_fullwin", seed] = raw
        windows[sid, "lstm_ae_fullwin"] = window
    if originals.keys() != control_scores.keys():
        raise ValueError("control and factual score identities differ")
    blocks = []
    for (sid, model, seed), raw in sorted(originals.items()):
        entry, series = inputs[sid]
        control = control_scores[sid, model, seed]
        amplitude = sorted((event for event in events[sid] if event.subtype == "amplitude_reduction"),
                           key=lambda event: event.start)
        history = windows[sid, model] - int(model != "lstm")
        prior_stop = -history
        for event in amplitude:
            sl = slice(event.start, event.stop)
            positions = np.arange(event.start, event.stop)
            delta = raw[sl] - control[sl]
            if not np.isfinite(delta).all():
                raise ValueError(f"{sid}/{model}/seed{seed}: missing event score")
            blocks.append(pd.DataFrame(dict(
                series_id=sid, source=entry["source"], event_id=int(event.event_id), start=event.start,
                stop=event.stop, model=model, seed=seed, row=positions,
                timestamp=series.timestamps[sl], factual=raw[sl], control=control[sl], delta=delta,
                lower=delta < 0, equal=delta == 0, higher=delta > 0, prior_event_in_input=positions - history < prior_stop,
            )))
            prior_stop = event.stop
    points = pd.concat(blocks, ignore_index=True)
    by_event = rate_rows(points, ["model", "source", "series_id", "event_id", "start", "stop"])
    by_seed = rate_rows(points, ["model", "seed"])
    by_source = rate_rows(points, ["model", "source"])
    summary = rate_rows(points, ["model"]).merge(
        by_source.groupby("model").lower_fraction.mean().rename("source_mean_lower_fraction"),
        on="model", validate="one_to_one").merge(
        by_event.assign(median_decreased=by_event.median_delta.lt(0)).groupby("model").agg(
            events=("event_id", "size"), negative_event_medians=("median_decreased", "sum")),
        on="model", validate="one_to_one")
    figures = representative_figures(by_event, inputs, points, originals, control_scores, output)
    sensitivity = rate_rows(points, ["model", "prior_event_in_input"])
    out = output / "tables" / OUTPUT
    for name, table in dict(points=points, by_event=by_event, by_seed=by_seed,
                            by_source=by_source, summary=summary, figures=figures, history_sensitivity=sensitivity).items():
        csv_write(table, out / f"b_{name}.csv")



def extend_rank(raw, normal_val):
    rank = normalize(raw, normal_val, "rank")
    z = normalize(raw, normal_val, "max")
    reference = normal_val & np.isfinite(raw)
    tail = np.isfinite(raw) & (raw > raw[reference].max())
    rank[tail] = 1 + (z[tail] - z[reference].max())
    return rank


def rank_records(dataset, inputs, scores, members, seeds, name, diagnostics):
    for sid, (_, series) in sorted(inputs.items()):
        normal_val = (series.splits == "val") & (series.labels == 0)
        test = series.splits == "test"
        for seed in seeds:
            components = [scores[sid][model, seed if model in LEARNED_MODELS else seeds[0]] for model in members]
            original = np.max([normalize(raw, normal_val, "rank") for _, raw in components], axis=0)
            extended = np.max([extend_rank(raw, normal_val) for _, raw in components], axis=0)
            np.testing.assert_array_equal(original[original < 1], extended[original < 1])
            for domain, mask in (
                ("test", test), ("normal", test & (series.labels == 0)),
                ("event", test & (series.labels == 1)), ("Point", test & series.frame.anomaly_type.eq("Point").to_numpy()),
            ):
                finite = mask & np.isfinite(original)
                diagnostics.append(dict(
                    dataset=dataset, model=name, series_id=sid, seed=seed, domain=domain,
                    points=int(finite.sum()), original_top=int((original[finite] == 1).sum()),
                    still_at_one=int((extended[finite] == 1).sum()), extended_above_one=int((extended[finite] > 1).sum()),
                ))
            yield sid, ("combined",), max(window for window, _ in components), seed, extended


def run_c_dataset(dataset, options, horizons, compositions, seeds):
    folder = DATA / dataset
    inputs, events = eligible_inputs(folder), read_events(folder)
    specs = {model: horizons[model] for members in compositions.values() for model in members}
    raw = read_single_scores(dataset, inputs, specs, seeds, RESULTS)
    measures, thresholds, diagnostics = [], [], []
    for composition, members in compositions.items():
        name = f"{composition}/rank-ext"
        run_seeds = seeds if any(model in LEARNED_MODELS for model in members) else seeds[:1]
        records = rank_records(dataset, inputs, raw, members, run_seeds, name, diagnostics)
        rows, cutoffs, *_ = evaluate_records(dataset, name, options, inputs, events, records)
        measures.extend(rows)
        thresholds.extend(cutoffs)
    return measures, thresholds, diagnostics


def run_c(output):
    config = read_config(ROOT / "configs" / "e4.yaml")
    options, seeds = config["evaluation"], config["seeds"]
    horizons, compositions, _ = development_selection(config, RESULTS / "tables" / "e0")
    with ProcessPoolExecutor(min(len(config["datasets"]), options["workers"]),
                             mp_context=mp.get_context("spawn")) as pool:
        tasks = [pool.submit(run_c_dataset, dataset, options, horizons, compositions, seeds)
                 for dataset in config["datasets"]]
        measures, thresholds, diagnostics = (
            pd.DataFrame([row for part in parts for row in part])
            for parts in zip(*(task.result() for task in tasks))
        )
    singles = select_single_rows(RESULTS / "tables" / "e1_e3" / "per_series.csv", horizons, seeds)
    deterministic = measures[measures.model.eq("H-baseline/rank-ext")]
    aligned = pd.concat([measures, *(deterministic.assign(seed=seed) for seed in seeds[1:])], ignore_index=True)
    # Give the shared E4 contrast function the full variants only. No member-removal runs were prescribed.
    comparisons = paired_comparisons(aligned, singles, dict.fromkeys(compositions, ()),
                                     {**config, "methods": ["rank-ext"]})
    summary = summarize(measures, options["bootstrap_samples"], options["bootstrap_seed"])
    summary = summary[summary.interval.eq("all")]
    reference = pd.read_csv(RESULTS / "tables" / "e4" / "summary.csv")
    rank_table = pd.concat([
        summary, reference[reference.interval.eq("all") & reference.model.str.endswith(("/rank", "/max"))]
    ], ignore_index=True)
    rank_table = rank_table[rank_table.metric.eq("PR-AUC")].copy()
    rank_table[["composition", "method"]] = rank_table.model.str.split("/", expand=True)
    rank_table = rank_table.pivot(index=["dataset", "composition", "scope", "aggregation"],
                                  columns="method", values="estimate").reset_index()
    rank_table["rank_ext_minus_rank"] = rank_table["rank-ext"] - rank_table["rank"]
    out = output / "tables" / OUTPUT
    for name, table in {
        "per_series": measures, "thresholds": thresholds, "summary": summary, "diagnostics": diagnostics,
        "rank_comparison": rank_table, **{name: comparisons[name] for name in
                                         ("robustness", "paired_vs_single", "strongest_single", "pr_auc_by_source")},
    }.items():
        csv_write(table, out / f"c_{name}.csv")


def hash_outputs(output):
    paths = []
    for model in ("lstm_ae_fullwin", "lstm_ae_fullwin_untrained", "mlp_ae_fullwin", "mlp_ae_fullwin_untrained"):
        paths.extend((output / "scores" / DATASET / model).glob("w*/seed*"))
    for folder, pattern in (("tables", "*.csv"), ("figures", "*.png")):
        paths.extend((output / folder / OUTPUT).glob(pattern))
    paths.extend((output / "e5b" / "controls").glob("*.csv"))
    paths.append(output / "e5b" / "control_scores.parquet")
    lines = []
    for path in sorted(paths):
        with path.open("rb") as stream:
            lines.append(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {path.relative_to(output)}")
    atomic_write(output / "tables" / OUTPUT / "sha256.txt", lambda tmp: tmp.write_text("\n".join(lines) + "\n"))
    print(f"SHA-256: {len(lines)} generated files", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "fits", "analysis"), default="all")
    parser.add_argument("--output", type=Path, default=RESULTS, help="write generated files beneath this root")
    args = parser.parse_args()
    if args.stage in ("all", "fits"):
        run_fits(args.output)
    if args.stage in ("all", "analysis"):
        config = read_config(ROOT / "configs" / "e2.yaml")
        folder = DATA / DATASET
        inputs, events = eligible_inputs(folder), read_events(folder)
        run_a(config, inputs, events, args.output)
        print("A tables written", flush=True)
        run_b(inputs, events, config["seeds"], args.output)
        print("B tables and figures written", flush=True)
        run_c(args.output)
        print("C tables written", flush=True)
        hash_outputs(args.output)


if __name__ == "__main__":
    # Import the named module so spawned processes resolve functions consistently.
    from scripts.rq2_robust import main

    main()
