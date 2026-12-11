"""Replay RQ2 fits for subtype PR-AUC and same-time amplitude controls on synth_dev2."""

import argparse
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts.evaluate import csv_write, indexed_positive, read_events, zero_train_variance, normal_train
from scripts.hc_measure import DATA_ROOT, SEEDS, TARGETS, fit_config, scope_values
from scripts.rq2_robust import rate_rows
from scripts.select_sources_v3 import read_source
from src.data import prepare_series
from src.models import RQ2_AUTOENCODERS
from src.rq2_train import fit_autoencoder, score_autoencoder
from src.run import cached_series, jobs_for, manifest_entries, worker_init, write_json
from src.train import fit, learned_scores

DATASET = "synth_dev2"
BASELINE = ROOT / "results/hillclimb/baseline/rq2__lstm_ae.json"


def restore_amplitude(series, source, entry, events):
    """Undo amplitude injection only, as in rq2_robust.build_controls."""
    if source.origin != entry["origin"] or source.minutes != entry["interval_minutes"]:
        raise ValueError(f"{source.name}: source provenance differs from the manifest")
    if not series.timestamps.as_unit("ns").equals(pd.DatetimeIndex(source.frame.timestamp).as_unit("ns")):
        raise ValueError(f"{source.name}: clean and injected timestamps differ")
    restored = np.zeros(len(series.values), dtype=bool)
    for event in events:
        span = slice(event.start, event.stop)
        if restored[span].any() or not (series.splits[span] == "test").all():
            raise ValueError(f"{source.name}: amplitude events overlap or extend outside test")
        if not (series.frame.event_id.iloc[span].astype(str) == event.event_id).all():
            raise ValueError(f"{source.name}: event rows differ from the contract")
        restored[span] = True
    clean = source.frame.value.to_numpy()
    normal = series.labels == 0
    np.testing.assert_allclose(series.frame.value.to_numpy()[normal], clean[normal], rtol=1e-13, atol=1e-13)
    frame = series.frame.copy()
    frame.loc[restored, "value"] = clean[restored]
    frame.loc[restored, ["label", "anomaly_type", "subtype", "event_id"]] = (0, "normal", "normal", 0)
    control = prepare_series(frame)
    np.testing.assert_array_equal(control.values[~restored], series.values[~restored])
    if (control.train_mean, control.train_std) != (series.train_mean, series.train_std):
        raise ValueError(f"{source.name}: control changes the train normalization")
    return control


def amplitude_points(raw, control, events, history):
    parts = []
    prior_stop = -history
    for event in sorted(events, key=lambda item: item.start):
        span = slice(event.start, event.stop)
        rows = np.arange(event.start, event.stop)
        delta = raw[span] - control[span]
        if not np.isfinite(delta).all():
            raise ValueError(f"event {event.event_id}: missing amplitude control score")
        parts.append(pd.DataFrame(dict(event_id=event.event_id, start=event.start, stop=event.stop,
                                       row=rows, factual=raw[span], control=control[span], delta=delta,
                                       lower=delta < 0, equal=delta == 0, higher=delta > 0,
                                       prior_event_in_input=rows - history < prior_stop,
                                       full_current_event_window=rows - history >= event.start)))
        prior_stop = event.stop
    return pd.concat(parts, ignore_index=True)


def replay(job, entries, events, controls):
    part, = job.parts
    name = job.model.removesuffix("_untrained")
    settings = job.settings
    first = part.members[0]
    series = cached_series(first.path, first.sha256)
    if name in RQ2_AUTOENCODERS:
        fitted = fit_autoencoder(series, name, settings, untrained=job.untrained)
        score = score_autoencoder
    else:
        fitted = fit(series, name, settings, untrained=job.untrained, measure_initial=True)
        score = learned_scores
    metrics, deltas = [], []
    for member in part.members:
        sid = member.series_id
        if sid not in entries:
            continue
        entry = entries[sid]
        series = cached_series(member.path, member.sha256)
        if zero_train_variance(normal_train(series)):
            continue
        raw = score(fitted.model, series, name, settings)
        positive = indexed_positive(len(raw), events[sid])
        keep = (series.splits == "test") & np.isfinite(raw) & ((series.labels == 0) | positive)
        pr_auc = average_precision_score(positive[keep], raw[keep])
        common = dict(model=job.model, source=entry["source"], series_id=sid, seed=settings.seed)
        metrics.append({**common, "key": entry["injection_subtype"], "PR-AUC": pr_auc})
        if sid in controls:
            clean = score(fitted.model, controls[sid], name, settings)
            deltas.append(amplitude_points(raw, clean, events[sid], settings.window - 1).assign(**common))
    return metrics, deltas


def diagnose(name, output):
    reference_path = BASELINE if name == "lstm_ae" else output / "hc_measure.json"
    reference = json.loads(reference_path.read_text())
    if (reference["model"], reference["dataset"], reference["seeds"], reference["rq"], reference["errors"]) != (
            name, DATASET, list(SEEDS), 2, 0):
        raise ValueError("diagnostics require a successful measurement on synth_dev2 with the fixed seeds")
    folder = DATA_ROOT / DATASET
    entries = {sid: row for sid, row in manifest_entries(folder).items()
               if row["injection_subtype"] in TARGETS[2]}
    events = {sid: tuple(SimpleNamespace(**event._asdict()) for event in group)
              for sid, group in read_events(folder).items() if sid in entries}
    sources = {row["source"]: row for row in json.loads((DATA_ROOT / "source_split.json").read_text())["sources"]
               if row["pool"] == "dev"}
    clean_sources, controls = {}, {}
    for sid, entry in entries.items():
        if entry["injection_subtype"] != "amplitude_reduction":
            continue
        name_source = entry["source"]
        if name_source not in clean_sources:
            row = sources[name_source]
            clean_sources[name_source] = read_source(name_source, row["family"], row["filename"])
        series = prepare_series(pd.read_csv(folder / "series" / f"{sid}.csv", keep_default_na=False))
        controls[sid] = restore_amplitude(series, clean_sources[name_source], entry, events[sid])

    jobs, cpu, mps = jobs_for(fit_config(DATASET, [name], SEEDS), DATA_ROOT, output)
    workers = mps if jobs[0].settings.device == "mps" else cpu
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"), initializer=worker_init) as pool:
        results = list(pool.map(replay, jobs, [entries] * len(jobs), [events] * len(jobs), [controls] * len(jobs)))
    point_metrics = pd.DataFrame([row for metrics, _ in results for row in metrics])
    pairs = pd.concat([block for _, deltas in results for block in deltas], ignore_index=True)
    subtype = (point_metrics.groupby(["model", "key", "source", "seed"])["PR-AUC"].mean()
               .groupby(level=["model", "key"]).agg(["mean", "count"]).reset_index())
    summary = rate_rows(pairs, ["model"])
    by_seed = rate_rows(pairs, ["model", "seed"])
    by_history = rate_rows(pairs, ["model", "prior_event_in_input"])
    in_event = rate_rows(pairs, ["model", "full_current_event_window"])
    reproduced = {}
    for variant, expected in [(name, reference["pr_auc"]["value"]),
                              (f"{name}_untrained", reference["untrained"]["pr_auc"])]:
        values = scope_values(point_metrics[point_metrics.model.eq(variant)], 2, "PR-AUC")["target"]
        observed = float(values.mean())
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12,
                                   err_msg=f"diagnostic replay differs from hc_measure for {variant}")
        reproduced[variant] = observed

    csv_write(point_metrics, output / "subtypes_by_series_seed.csv")
    csv_write(pairs, output / "amplitude_pairs.csv")
    write_json(output / "diagnostics.json", dict(
        dataset=DATASET, model=name, seeds=list(SEEDS), replay_pr_auc=reproduced,
        subtype_pr_auc=subtype.to_dict("records"), amplitude=summary.to_dict("records"),
        amplitude_by_seed=by_seed.to_dict("records"), amplitude_by_prior_event=by_history.to_dict("records"),
        amplitude_by_full_current_window=in_event.to_dict("records"),
        amplitude_events=int(pairs[["series_id", "event_id"]].drop_duplicates().shape[0]),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("lstm_ae", *RQ2_AUTOENCODERS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.model, args.output)


if __name__ == "__main__":
    from scripts.rq2_hc_diagnose import main

    main()
