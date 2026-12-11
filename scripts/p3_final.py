"""Run the locked SECANT P3 comparisons, or verify them on development scores."""

import argparse
import hashlib
import itertools
import json
import logging
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import evaluate, fusion_v3 as fusion, fusion_v3_headroom as headroom, hc_measure as hc
from scripts.e5_analysis import ap, marker_points
from scripts.inject_v3 import hashes
from src.run import atomic_write, read_config, run, window_steps, write_json
from src.scoring import fit_thresholds, threshold_points

LOG = logging.getLogger("secant.p3")
RESULTS = ROOT / "results"
OUT = RESULTS / "p3"
DEV, SYNTH, NAB, MICROSOFT = "synth_dev2", "synth_eval2", "real_nab", "real_microsoft"
DATASETS = {SYNTH: SYNTH, NAB: "real_nab_v3", MICROSOFT: "real_microsoft_v3"}
PREREG_SHA256 = "1d012460a55046e7ee20b2867ec4fb0cac6b5ec09b06020a6362ff9920a4833c"
STATISTICAL = (*hc.BASELINES, "segstat_calres")
# Scope confirmed by the lead before opening evaluation (Orca msg_e4f9f64874ef).
LEARNED = (*hc.LEARNED_MODELS, *hc.CONTEXT_VARIANTS, "ae_timecond", "ctx_lstm_ens",
           "ctx_calres_mse", "ae_calres")
MODELS = (*STATISTICAL, *LEARNED)
FISHER = "mixed__fuse_fisher"
SCORERS = (*MODELS, *(f"{model}_untrained" for model in LEARNED), FISHER)
ECHO_MODELS = ("context_lstm", "context_lstm_calendar", "ctx_calres_mse", "lstm")
MAIN = (
    ("S1", SYNTH, 1, "context_lstm", "context_lstm_untrained"),
    ("S2", SYNTH, 1, "context_lstm", "moving_average"),
    ("S3", SYNTH, 2, "lstm_ae", "lstm"),
    ("S4", SYNTH, 2, "ae_timecond", "ae_timecond_untrained"),
    ("S5", SYNTH, 2, "ae_timecond", "segstat_calres"),
    ("S6", SYNTH, 3, "context_lstm_calendar", "context_lstm_calendar_untrained"),
    ("S7", SYNTH, 3, "context_lstm_calendar", "calendar_median"),
    ("S8", SYNTH, 4, FISHER, "context_lstm_calendar"),
    ("R1", SYNTH, 2, "segstat_calres", "segment_statistics"),
    ("R2", SYNTH, 3, "ctx_calres_mse_untrained", "calendar_median"),
    ("N1", NAB, None, FISHER, "context_lstm_calendar"),
    ("M1", MICROSOFT, None, FISHER, "context_lstm_calendar"),
)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check_lock():
    prereg = digest(ROOT / "reports/PREREG_v3.md")
    folder = hc.DATA_ROOT / SYNTH
    lock_path = folder / "LOCK.json"
    lock = json.loads(lock_path.read_text())
    artifacts = hashes(folder)
    inputs = {name: digest(ROOT / name) if (ROOT / name).is_file() else None for name in lock["inputs"]}
    changed = sorted(name for name in lock["artifacts"].keys() | artifacts.keys()
                     if artifacts.get(name) != lock["artifacts"].get(name))
    changed_inputs = sorted(name for name in inputs if inputs[name] != lock["inputs"][name])
    ok = prereg == PREREG_SHA256 and lock["dataset"] == SYNTH and not (changed or changed_inputs)
    return dict(ok=ok, prereg_sha256=prereg, expected_prereg_sha256=PREREG_SHA256,
                dataset=lock["dataset"], lock_sha256=digest(lock_path), artifact_count=len(artifacts),
                input_count=len(inputs), changed_artifacts=changed, changed_inputs=changed_inputs)


def permutation(source_scores):
    """Exchange both model columns as a block within each source."""
    count = len(source_scores)
    if count < 2:
        return None, 0
    exact = count <= 15
    if exact:
        allocation = np.arange(2 ** count, dtype=np.uint32)[:, None]
        swaps = ((allocation >> np.arange(count, dtype=np.uint32)) & 1).astype(bool)
    else:
        swaps = np.random.default_rng(0).integers(0, 2, size=(10000, count)).astype(bool)
    observed = np.diff(hc.scores_after_resample(source_scores, axis=0))[0]
    permuted = np.where(swaps[:, :, None, None], source_scores[:, ::-1], source_scores)
    differences = np.diff(hc.scores_after_resample(permuted, axis=1), axis=1)[:, 0]
    exceedances = np.count_nonzero(np.abs(differences) >= abs(observed) - 1e-15)
    add_observed = int(not exact)
    return float((exceedances + add_observed) / (len(swaps) + add_observed)), len(swaps)


def holm(p_values):
    """Adjust the single registered family, preserving the input order."""
    adjusted = [None] * len(p_values)
    ordered = sorted((p, index) for index, p in enumerate(p_values) if p is not None)
    largest = 0.0
    for rank, (p, index) in enumerate(ordered):
        largest = max(largest, (len(ordered) - rank) * p)
        adjusted[index] = min(largest, 1.0)
    return adjusted


def decision(row):
    low, high = row["ci95"]
    if low is None:
        return "판정 보류"
    if low <= 0 <= high:
        return "차이 없음"
    if row["holm_p"] > .05:
        return "Holm 보정 후 차이 확인 안 됨"
    return "후보가 높음" if row["difference"] > 0 else "후보가 낮음"


def estimate(source_scores, *, test=False):
    """Summarize paired source-by-model-by-type inputs using the W16 reducer."""
    total, models, _ = source_scores.shape
    values = hc.scores_after_resample(source_scores, axis=0) if total else np.full(models, np.nan)
    draws = hc.bootstrap_scores(source_scores)
    difference = values[0] - values[1:].max() if models > 1 else values[0]
    draw_diff = draws[:, 0] - draws[:, 1:].max(axis=1) if models > 1 else draws[:, 0]
    row = dict(value=hc.number(values[0]), reference=hc.number(values[1:].max()) if models > 1 else None,
               model_values=[hc.number(value) for value in values], difference=hc.number(difference),
               ci95=hc.ci(draw_diff, total), sources=total, bootstrap_draws=len(draws))
    if test:
        row["p"], row["permutations"] = permutation(source_scores) if len(draws) else (None, 0)
    return row


def reduce_aligned_frames(frames, models, rq):
    # The frames already contain each seed's own paired point masks, even for statistical models.
    columns = [hc.scope_values(frames[model], rq, "PR-AUC") for model in models]
    index = columns[0].index
    dimensions = columns[0].shape[1]
    sources = index.get_level_values("source").unique()
    grid = pd.MultiIndex.from_product([sources, hc.SEEDS], names=["source", "seed"])
    models_and_types = np.stack([frame.reindex(grid).to_numpy() for frame in columns], axis=1)
    matrix = models_and_types.reshape(len(sources), len(hc.SEEDS), len(models), dimensions)
    matrix = hc.matched_models(matrix, list(range(len(models))))
    by_source = hc.finite_mean(matrix, axis=1)
    return by_source[np.isfinite(by_source[:, 0]).any(axis=1)]


@dataclass
class Data:
    dataset: str
    inputs: dict
    events: dict
    keys: dict
    labels: dict
    scores: dict


def seed_for(model, seed):
    return hc.SEEDS[0] if model in STATISTICAL else seed


def read_data(dataset, workspace, config):
    folder = hc.DATA_ROOT / dataset
    synthetic = dataset in (DEV, SYNTH)
    inputs = {sid: (entry, series) for sid, entry, series in evaluate.evaluation_inputs(folder)
              if not synthetic or not evaluate.zero_train_variance(evaluate.normal_train(series))}
    events = evaluate.read_events(folder)
    keys = hc.candidate_keys(dataset) if synthetic else {}
    labels = {sid: marker_points(SimpleNamespace(folder=folder), sid) if dataset == NAB else series.labels
              for sid, (_, series) in inputs.items()}
    score = {}
    split = json.loads((hc.DATA_ROOT / "source_split.json").read_text()) if synthetic else {"sources": []}
    weak = {row["source"] for row in split["sources"] if row["stratum"] == "weak_cpu"}
    for _, model, horizons, latent, seeds, _, _, _ in evaluate.evaluation_tasks(config, hc.DATA_ROOT, workspace):
        records = evaluate.model_records(dataset, model, horizons, latent, seeds, workspace, inputs)
        for sid, _, window, raw_seed, raw in records:
            entry, series = inputs[sid]
            if model == "calendar_median" and entry.get("source") in weak:
                raw = hc.weak_calendar_score(series)
            score[sid, model, raw_seed] = (window, raw)
    for seed in hc.SEEDS:
        for case in fusion.calibrated_cases(inputs, score, fusion.COMPOSITIONS["mixed"], seed):
            score[case.sid, FISHER, seed] = (case.window, fusion.reduce_cases("fuse_fisher", case, {}))
    return Data(dataset, inputs, events, keys, labels, score)


def save_effective_scores(data, workspace):
    """Persist the W16 weak-CPU calendar scores and the W18 Fisher scores used in P3."""
    folder = workspace / "scores" / data.dataset
    groups = {}
    for (sid, model, seed), (window, raw) in data.scores.items():
        if model not in ("calendar_median", FISHER):
            continue
        _, series = data.inputs[sid]
        frame = pd.DataFrame(dict(series_id=sid, timestamp=series.timestamps, raw=raw))
        groups.setdefault((model, window, seed), []).append(frame)
    for (model, window, seed), frames in groups.items():
        path = folder / model / f"w{window}" / f"seed{seed}.parquet"
        if model == "calendar_median":
            # Keep the fit partition intact. This companion contains the measured calendar score.
            path = path.with_name(f"seed{seed}.w16_effective.parquet")
        frame = pd.concat(frames, ignore_index=True).sort_values(["series_id", "timestamp"], ignore_index=True)
        atomic_write(path, lambda temp: frame.to_parquet(temp, index=False))


def pair_rows(data, models, *, official=False):
    """Align model scores before evaluating point AP; preserve all label-positive test rows."""
    for sid, (entry, series) in data.inputs.items():
        labels = (series.labels if official else data.labels[sid]).astype(bool)
        test = series.splits == "test"
        source = entry.get("source", sid) if data.keys else sid
        for seed in hc.SEEDS:
            scores = [data.scores.get((sid, model, seed_for(model, seed))) for model in models]
            if any(item is None for item in scores):
                common = np.zeros(len(test), dtype=bool)
            else:
                common = test & np.logical_and.reduce([np.isfinite(raw) for _, raw in scores])
            positives = int((common & labels).sum())
            values = [ap(labels[common], raw[common]) for _, raw in scores] if positives else [np.nan] * len(models)
            yield dict(series_id=sid, source=source, seed=seed, key=data.keys.get(sid),
                       test_points=int(test.sum()), points=int(common.sum()), positives=positives,
                       events=sum(test[event.start] for event in data.events.get(sid, ()))), values


def pair_estimate(data, models, rq, *, test=False, official=False):
    rows = [(row, vals) for row, vals in pair_rows(data, models, official=official)
            if rq is None or row["key"] in hc.TARGETS[rq]]
    frames = {model: pd.DataFrame([dict(row, **{"PR-AUC": vals[i]}) for row, vals in rows])
              for i, model in enumerate(models)}
    if rq is None:
        columns = [frame.groupby("source")["PR-AUC"].mean() for frame in frames.values()]
        means = pd.concat(columns, axis=1).dropna(how="any").to_numpy()[:, :, None]
    else:
        means = reduce_aligned_frames(frames, models, rq)
    summary = estimate(means, test=test)
    paired = [row for row, _ in rows if row["positives"]]
    coverage = dict(series=len({r["series_id"] for r in paired}),
                    series_available=len({r["series_id"] for r, _ in rows}),
                    series_seed=len(paired), series_seed_available=len(rows),
                    no_positive_series_seed=sum(not r["positives"] for r, _ in rows),
                    no_common_score_series_seed=sum(not r["points"] for r, _ in rows),
                    positive_points=int(sum(r["positives"] for r in paired)),
                    scored_points=int(sum(r["points"] for r in paired)),
                    common_points=int(sum(r["points"] for r, _ in rows)),
                    available_test_points=int(sum(r["test_points"] for r, _ in rows)),
                    excluded_series=[{k: row[k] for k in ("series_id", "seed", "points", "positives")}
                                     for row, _ in rows if not row["positives"]])
    return dict(summary, candidate=models[0], comparators=list(models[1:]), rq=rq, **coverage)


def primary(datasets):
    rows = [dict(pair_estimate(datasets[dataset], (candidate, reference), rq, test=True),
                 id=ident, dataset=dataset, reference_model=reference)
            for ident, dataset, rq, candidate, reference in MAIN]
    assert len(rows) == 12
    for row, adjusted in zip(rows, holm([row["p"] for row in rows])):
        row.update(holm_p=adjusted)
        row["decision"] = decision(row)
    return rows


def point_frames(data, vus_window, *, official=False):
    """Use the point branch of the existing metrics and threshold implementation."""
    metrics = {model: [] for model in SCORERS}
    for sid, (entry, series) in data.inputs.items():
        wmax = window_steps("24h", float(entry["interval_minutes"]))
        test = series.splits == "test"
        labels = series.labels.astype(bool) if official else data.labels[sid].astype(bool)
        events = data.events.get(sid, ())
        test_events = tuple(event for event in events if test[event.start])
        regions = evaluate.alert_regions(series, events, wmax)
        source = entry.get("source", sid) if data.keys else sid
        for model in SCORERS:
            seeds = hc.SEEDS[:1] if model in STATISTICAL else hc.SEEDS
            for seed in seeds:
                item = data.scores.get((sid, model, seed))
                if item is None:
                    continue
                _, raw = item
                points = pd.DataFrame({"point": raw})
                n_val = int(threshold_points(points, series, wmax).point.count())
                cutoff = fit_thresholds(points, series, post_window=wmax)["point"]
                alerts = raw >= cutoff if cutoff is not None else None
                keep = test & np.isfinite(raw)
                row = evaluate.range_metrics(raw, labels, keep, cutoff, alerts, test_events, regions,
                                             vus_window, {})
                denominators = {f"FPR_{key}_points": int((keep & ~labels & region).sum())
                                for key, region in regions.items()}
                metrics[model].append(dict(row, **denominators, series_id=sid, source=source,
                                           seed=seed, key=data.keys.get(sid), n_val=n_val,
                                           threshold_fitted=cutoff is not None,
                                           events=len(test_events), points=int(keep.sum()),
                                           positive_points=int((keep & labels).sum()),
                                           FPR_points=int((keep & ~labels).sum()),
                                           gate_passed=entry.get("type_gate_passed") is True))
    return {model: (pd.DataFrame(rows), sum(not row["threshold_fitted"] for row in rows))
            for model, rows in metrics.items()}


def metric_summary(frame, rq, metric, denominator):
    """W16 source macro for point metrics, with cluster CI and observation counts."""
    point = frame if rq is None else frame[frame.key.isin(hc.TARGETS[rq])]
    if rq is None:
        means = point.groupby("source")[metric].mean()
    else:
        scoped = hc.scope_values(point, rq, metric)
        means = scoped.groupby(level="source").mean()
    scores = means.to_numpy().reshape(len(means), 1, -1)
    scores = scores[np.isfinite(scores[:, 0]).any(axis=1)]
    summary = estimate(scores)
    valid = point[point[metric].notna()]
    return dict(value=summary["value"], ci95=summary["ci95"], sources=summary["sources"],
                scored_series=int(valid.series_id.nunique()), available_series=int(point.series_id.nunique()),
                scored_series_seed=len(valid), available_series_seed=len(point),
                numerator_denominator=int(valid[denominator].sum()),
                available_denominator=int(point[denominator].sum()),
                missing_thresholds=int((~point.threshold_fitted).sum()))


def headroom_cases(data):
    keys_to_type = {key: kind for kind, keys in hc.SUBTYPES.items() for key in keys}
    for sid, (entry, series) in sorted(data.inputs.items()):
        test = series.splits == "test"
        val = (series.splits == "val") & (series.labels == 0)
        start = int(np.flatnonzero(test)[0])
        events = tuple(slice(event.start - start, event.stop - start)
                       for event in data.events[sid] if test[event.start])
        normal = series.labels[test] == 0
        for seed in hc.SEEDS:
            scores = [data.scores[sid, model, seed_for(model, seed)][1] for model in headroom.MODELS]
            log_p = np.column_stack([fusion.neg_log_p(raw, val)[test] for raw in scores])
            if not np.isfinite(log_p).all():
                raise ValueError(f"{data.dataset}/{sid}/seed{seed}: W18b requires common finite test coverage")
            # Only the registered W18b matched-budget regime is used, whose alerts depend solely on log_p.
            test_raw = np.column_stack([raw[test] for raw in scores])
            yield headroom.Case(sid, entry["source"], seed, keys_to_type[data.keys[sid]], data.keys[sid],
                                normal, events, test_raw, log_p, np.zeros(log_p.shape, dtype=bool), test_raw)


def budget_interval(cases, group, scope, cutoffs):
    """Cluster intervals conditional on the W18b cutoffs fixed from the full test normal pool."""
    models = fusion.COMPOSITIONS[group]
    columns = [headroom.MODELS.index(model) for model in models]
    grouped = {}
    selected = [case for case in cases if scope in ("overall", case.kind)]
    for case in selected:
        cutoff = cutoffs[case.seed]
        raw = case.log_p[:, columns]
        singles = raw >= [cutoff["singles"][model] for model in models]
        union = raw.max(axis=1) >= cutoff["unions"][group]
        alerts = np.column_stack((singles, union))
        hits = headroom.event_hits(alerts, case.events).sum(axis=0)
        false = alerts[case.normal].sum(axis=0)
        values = np.stack((hits, false, np.full(len(hits), len(case.events)),
                           np.full(len(hits), case.normal.sum())))
        key = (case.source, case.seed)
        grouped[key] = grouped.get(key, 0) + values
    sources = sorted({case.source for case in selected})
    empty = np.zeros((4, len(models) + 1))
    scores = np.array([[grouped.get((source, seed), empty) for seed in hc.SEEDS] for source in sources])
    sampled = scores[hc.sample_indices(len(sources))].sum(axis=1)
    ratios = sampled[:, :, :2, :] / sampled[:, :, 2:, :]
    rates = hc.finite_mean(ratios, axis=1)
    return {model: dict(recall_ci95=hc.ci(rates[:, 0, index], len(sources)),
                        fpr_ci95=hc.ci(rates[:, 1, index], len(sources)))
            for index, model in enumerate((*models, "union"))}


def measure_budget(data, *, intervals):
    cases = list(headroom_cases(data))
    cutoffs, rows = {}, []
    for seed in hc.SEEDS:
        seed_rows, _, cutoff = headroom.measure_seed(cases, seed)
        rows.extend(seed_rows)
        cutoffs[seed] = cutoff
    summary = [row for row in headroom.summarize_headroom(rows) if row["regime"] == "one_percent_matched"]
    if intervals:
        for row in summary:
            row["intervals"] = budget_interval(cases, row["composition"], row["scope"], cutoffs)
    return summary, [row for row in rows if row["regime"] == "one_percent_matched"], cutoffs


def compare_dev(data, frames, workspace):
    """Require the original hc and W18 figures, and check the new paired wrapper."""
    refs = {f"rq{rq}__{model}": (fusion.BASELINE / f"rq{rq}__{model}.json", model, rq)
            for model in SCORERS if model not in {FISHER, "segstat_calres"}
            for rq in hc.TARGETS if (fusion.BASELINE / f"rq{rq}__{model}.json").exists()}
    for model, rq, path in (
        ("ae_timecond", 2, "rq2/ae_timecond/hc_measure.json"),
        ("ae_calres", 2, "rq2/ae_calres/hc_measure.json"),
        ("segstat_calres", 2, "rq2/segstat_calres/hc_measure.json"),
        ("ctx_calres_mse", 3, "rq3/ctx_calres_mse.json"),
        ("ctx_lstm_ens", 1, "rq1/ctx_lstm_ens.json"),
    ):
        refs[model] = (fusion.OUTPUT.parent / path, model, rq)
    differences = {}
    for key, (path, model, rq) in refs.items():
        expected = json.loads(path.read_text())
        actual = hc.report(frames, 0, {}, DEV, model, rq, hc.SEEDS)
        if unequal := fusion.field_differences(expected, actual):
            differences[key] = unequal
    expected = json.loads((fusion.OUTPUT / f"{FISHER}.json").read_text())
    actual = hc.report(frames, 0, {}, DEV, FISHER, 4, hc.SEEDS)
    fields = ("pr_auc", "by_type_pr_auc", "counts", "guards", "missing_thresholds")
    for name in fields:
        if unequal := fusion.field_differences(expected[name], actual[name], name):
            differences[f"{FISHER}/{name}"] = unequal
    old = expected["best_single_delta"]
    row = pair_estimate(data, (FISHER, "context_lstm_calendar"), 4)
    for field, observed in (("value", row["difference"]), ("ci95", row["ci95"]),
                            ("paired_candidate_pr_auc", row["value"]), ("paired_single_pr_auc", row["reference"])):
        if not np.allclose(observed, old[field], rtol=0, atol=1e-12):
            differences[f"{FISHER}/paired/{field}"] = dict(saved=old[field], replay=observed)
    budget, _, _ = measure_budget(data, intervals=False)
    old_budget = json.loads((headroom.OUTPUT / "event_headroom.json").read_text())["summary"]
    old_budget = [row for row in old_budget if row["regime"] == "one_percent_matched"]
    if unequal := fusion.field_differences(old_budget, budget):
        differences["W18b"] = unequal
    return dict(ok=not differences, hc_reports=len(refs), w18_fisher_fields=list(fields),
                w18_fisher_paired_fields=4, w18b_matched_rows=len(budget), differences=differences,
                dataset=DEV, seeds=list(hc.SEEDS), runner_sha256=digest(Path(__file__)),
                dev_score_workspace=workspace.name)


def write_table(name, rows):
    write_json(OUT / f"{name}.json", rows)
    flat = [{key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
             for key, value in row.items()} for row in rows]
    atomic_write(OUT / f"{name}.csv", lambda temp: pd.DataFrame(flat).to_csv(temp, index=False))


def supplements(datasets, synth_frames, dev):
    synth = datasets[SYNTH]
    gain = []
    for rq in hc.TARGETS:
        for model in SCORERS:
            if model == FISHER:
                continue
            control = f"{model}_untrained" if model in LEARNED else None
            comparators = tuple(dict.fromkeys((*([control] if control else []), *STATISTICAL)))
            gain.append(pair_estimate(synth, (model, *comparators), rq))
    write_table("learning_gain", gain)
    contrasts = [
        pair_estimate(synth, ("ctx_lstm_ens", "ctx_lstm_ens_untrained", "moving_average"), 1),
        pair_estimate(synth, ("ctx_calres_mse", "calendar_median"), 3),
    ]
    write_table("supplementary_contrasts", contrasts)
    false_alerts, echoes, gated, vus, recall = [], [], [], [], []
    for model, (frame, _) in synth_frames.items():
        for rq in hc.TARGETS:
            base = dict(dataset=SYNTH, model=model, rq=rq)
            false_alerts.append(dict(base, **metric_summary(frame, rq, "FPR", "FPR_points")))
            if model in ECHO_MODELS:
                for name in ("FPR_echo_1d", "FPR_echo_7d"):
                    echoes.append(dict(base, metric=name, **metric_summary(frame, rq, name, f"{name}_points")))
            gate = frame[frame.gate_passed]
            for label, bucket, metric, denom in (("all", vus, "VUS-PR", "points"),
                                                  ("passed", vus, "VUS-PR", "points"),
                                                  ("all", recall, "Event Recall", "events"),
                                                  ("passed", recall, "Event Recall", "events"),
                                                  ("passed", gated, "PR-AUC", "positive_points")):
                selected = gate if label == "passed" else frame
                bucket.append(dict(base, gate=label, **metric_summary(selected, rq, metric, denom)))
    write_table("normal_fpr", false_alerts)
    write_table("echo_fpr", echoes)
    write_table("gate_pr_auc", gated)
    write_table("vus_pr", vus)
    write_table("event_recall", recall)
    budget, by_seed, cutoffs = measure_budget(synth, intervals=True)
    write_table("matched_budget", budget)
    write_table("matched_budget_by_seed", by_seed)
    write_json(OUT / "matched_budget_cutoffs.json", {str(seed): row for seed, row in cutoffs.items()})
    nab = datasets[NAB]
    official = point_frames(nab, 0, official=True)
    nab_rows, real_rows = [], []
    for model in SCORERS:
        frame = official[model][0]
        nab_rows.append(dict(model=model, **{
            name: metric_summary(frame, None, metric, denom)
            for name, metric, denom in (("pr_auc", "PR-AUC", "positive_points"),
                                         ("event_recall", "Event Recall", "events"))
        }))
        for dataset in (NAB, MICROSOFT):
            real_rows.append(dict(pair_estimate(datasets[dataset], (model,), None), dataset=dataset))
    write_table("nab_official_windows", nab_rows)
    write_table("real_model_pr_auc", real_rows)
    write_table("dev_primary", dev)


def development(workspace):
    # Copy links to the cached files, never directories. The fit writer can replace
    # a stale link atomically in the temporary workspace without updating W16/W18.
    cached = RESULTS / "scores" / DEV
    for path in cached.glob("*/*/seed*.*"):
        link = workspace / path.relative_to(RESULTS)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(path)
    config = hc.fit_config(DEV, MODELS, hc.SEEDS)
    if run(config, hc.DATA_ROOT, workspace):
        raise RuntimeError("development fitting did not complete")
    data = read_data(DEV, workspace, config)
    frames = point_frames(data, 0)
    evidence = compare_dev(data, frames, workspace)
    write_json(OUT / "dev_dry_run.json", evidence)
    if not evidence["ok"]:
        raise RuntimeError("development replay differs; see dev_dry_run.json")
    rows = [dict(pair_estimate(data, (candidate, reference), rq), id=ident, dataset=DEV)
            for ident, dataset, rq, candidate, reference in MAIN if dataset == SYNTH]
    write_table("dev_primary", rows)
    LOG.info("Dev passed: %d hc_measure reports, Fisher values and contrast, and %d W18b rows",
             evidence["hc_reports"], evidence["w18b_matched_rows"])


def final(workspace, lock):
    hc.require_access(SYNTH)
    replay = json.loads((OUT / "dev_dry_run.json").read_text())
    if not replay["ok"] or replay["runner_sha256"] != digest(Path(__file__)):
        raise RuntimeError("the current runner needs a passing development replay")
    named_paths = {dataset: RESULTS / "scores" / name for dataset, name in DATASETS.items()}
    if any(path.exists() for path in named_paths.values()):
        raise RuntimeError("one or more final raw score directories already exist")
    with (OUT / "final_run_started.json").open("x") as started:
        json.dump(dict(lock=lock, runner_sha256=replay["runner_sha256"], datasets=list(DATASETS),
                       seeds=list(hc.SEEDS), models=list(SCORERS)), started, indent=2)
    datasets = {}
    for dataset, destination in named_paths.items():
        config = hc.fit_config(dataset, MODELS, hc.SEEDS)
        LOG.info("Opening %s for its single final evaluation", dataset)
        fit_errors = run(config, hc.DATA_ROOT, workspace)
        if not fit_errors:
            datasets[dataset] = read_data(dataset, workspace, config)
            save_effective_scores(datasets[dataset], workspace)
        shutil.move(workspace / "scores" / dataset, destination)
        if fit_errors:
            raise RuntimeError(f"{dataset}: {fit_errors} failures in fitting or partition publication")
    write_table("primary", primary(datasets))
    vus_window = read_config(ROOT / "configs/e4.yaml")["evaluation"]["vus_window"]
    frames = point_frames(datasets[SYNTH], vus_window)
    supplements(datasets, frames, json.loads((OUT / "dev_primary.json").read_text()))
    write_json(OUT / "final_run_complete.json", dict(ok=True, primary_comparisons=len(MAIN),
                                                   datasets=list(DATASETS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(DEV, "final"), required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    OUT.mkdir(parents=True, exist_ok=True)
    lock = check_lock()
    write_json(OUT / "lock_check.json", lock)
    if not lock["ok"]:
        raise RuntimeError("preregistration or data fingerprint mismatch; see lock_check.json")
    LOG.info("Lock matches: %s, %d generated files, %d frozen inputs",
             lock["prereg_sha256"], lock["artifact_count"], lock["input_count"])
    with tempfile.TemporaryDirectory(prefix=f"secant-p3-{args.dataset}-") as temporary:
        workspace = Path(temporary)
        if args.dataset == DEV:
            development(workspace)
        else:
            final(workspace, lock)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
