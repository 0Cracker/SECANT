"""Evaluate W18 fusions using stored synth_dev2 scores and the W16 harness."""

import argparse
import csv
import fcntl
import io
import json
import logging
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from scripts import hc_measure as hc
from scripts.e4_combine import normalize
from scripts.rq2_robust import extend_rank
from src.run import model_spec, write_json

DATASET = "synth_dev2"
OUTPUT = ROOT / "results/hillclimb/rq4"
BASELINE = OUTPUT.parent / "baseline"
COMPOSITIONS = {
    "learned": ("lstm", "lstm_ae", "context_lstm"),
    "no_training": ("moving_average", "segment_statistics", "calendar_median"),
    "mixed": ("lstm", "context_lstm_calendar", "segment_statistics", "calendar_median"),
}
METHODS = ("max", "mean", "rank-ext", "fuse_pmin", "fuse_fisher", "fuse_stack")
SINGLE_MODELS = tuple(dict.fromkeys((*hc.BASELINES, *(m for members in COMPOSITIONS.values() for m in members))))
LOG = logging.getLogger("secant.fusion")


def neg_log_p(raw, normal_val):
    """Empirical upper tail, continued in log space beyond the validation maximum."""
    finite = np.isfinite(raw)
    reference = np.sort(raw[normal_val & finite].astype(float))
    if not len(reference):
        raise ValueError("a detector has no finite normal validation scores")
    values = raw[finite].astype(float)
    counts = len(reference) - np.searchsorted(reference, values, side="left")
    inside = counts > 0
    scores = np.empty_like(values)
    scores[inside] = np.log(len(reference) / counts[inside])
    scale = reference.std() if reference[0] != reference[-1] else 1.0
    scores[~inside] = np.log1p(len(reference)) + (values[~inside] - reference[-1]) / scale
    out = np.full(len(raw), np.nan)
    out[finite] = scores
    return out


def point_frame(result, keys):
    metrics, thresholds = map(pd.DataFrame, result[:2])
    point = metrics.loc[metrics.scope.eq("overall") & metrics.aggregation.eq("point")].copy()
    point["key"] = point.series_id.map(keys)
    missing = int((thresholds.aggregation.eq("point") & thresholds.status.ne("fitted")).sum())
    return point, missing


def field_differences(saved, calculated, field=""):
    if isinstance(saved, dict) and isinstance(calculated, dict) and saved.keys() == calculated.keys():
        return [item for key in saved for item in field_differences(saved[key], calculated[key], f"{field}/{key}")]
    if isinstance(saved, list) and isinstance(calculated, list) and len(saved) == len(calculated):
        return [item for i, value in enumerate(saved)
                for item in field_differences(value, calculated[i], f"{field}/{i}")]
    return [] if saved == calculated else [dict(field=field, saved=saved, replay=calculated)]


def verify_baselines(score_workspace, output):
    """Read existing partitions only and reproduce all relevant W16 reports exactly."""
    config = hc.fit_config(DATASET, SINGLE_MODELS, hc.SEEDS)
    tasks = hc.evaluate.evaluation_tasks(config, hc.DATA_ROOT, score_workspace)
    keys = hc.candidate_keys(DATASET)
    frames, failures = {}, {}
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as pool:
        for model, result, error in pool.map(hc.measure_task, tasks):
            if error is None:
                frames[model] = point_frame(result, keys)
            else:
                failures[model] = error
    differences = {}
    for rq in hc.TARGETS:
        for _, model, *_ in tasks:
            key = f"rq{rq}__{model}"
            saved = json.loads((BASELINE / f"{key}.json").read_text())
            replay = hc.report(frames, 0, failures, DATASET, model, rq, hc.SEEDS)
            if unequal := field_differences(saved, replay):
                differences[key] = unequal
    evidence = dict(all_fields_exact=not (differences or failures), reports_compared=len(tasks) * len(hc.TARGETS),
                    score_workspace=str(score_workspace), rq=list(hc.TARGETS), seeds=list(hc.SEEDS),
                    models=sorted(frames), failures=failures, differences=differences)
    write_json(output / "baseline_replay.json", evidence)
    if not evidence["all_fields_exact"]:
        raise ValueError(f"W16 baseline replay differs; see {output / 'baseline_replay.json'}")
    LOG.info("Matched %d W16 baseline reports field for field", evidence["reports_compared"])
    return frames, config["evaluation"], keys


def load_scores(score_workspace, inputs, models):
    split = json.loads((hc.DATA_ROOT / "source_split.json").read_text())
    weak = {row["source"] for row in split["sources"] if row["stratum"] == "weak_cpu"}
    scores = {}
    for model in models:
        seeds = hc.SEEDS[:1] if model in hc.BASELINES else hc.SEEDS
        _, _, _, latent, horizons = model_spec(dict(id=model, horizons=[hc.HORIZONS.get(model, "2h")]), [])
        records = hc.evaluate.model_records(DATASET, model, horizons, latent, seeds, score_workspace, inputs)
        for sid, _, window, seed, raw in records:
            entry, series = inputs[sid]
            if model == "calendar_median" and entry["source"] in weak:
                raw = hc.weak_calendar_score(series)
            scores[sid, model, seed] = window, raw
    return scores


def component(scores, sid, model, seed):
    return scores[sid, model, hc.SEEDS[0] if model in hc.BASELINES else seed]


@dataclass
class Case:
    sid: str
    source: str
    window: int
    labels: np.ndarray
    test: np.ndarray
    z: np.ndarray
    rank: np.ndarray
    log_p: np.ndarray


def calibrated_cases(inputs, scores, members, seed):
    cases = []
    for sid, (entry, series) in sorted(inputs.items()):
        components = [component(scores, sid, model, seed) for model in members]
        normal_val = (series.splits == "val") & (series.labels == 0)
        raw = [values for _, values in components]
        cases.append(Case(sid, entry["source"], max(w for w, _ in components),
                          series.labels, series.splits == "test",
                          np.column_stack([normalize(values, normal_val, "max") for values in raw]),
                          np.column_stack([extend_rank(values, normal_val) for values in raw]),
                          np.column_stack([neg_log_p(values, normal_val) for values in raw])))
    return cases


def stack_fit(features, labels):
    fit = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, tol=1e-8)
    fit.fit(features, labels)
    return dict(intercept=float(fit.intercept_[0]), coefficients=fit.coef_[0].tolist())


def stack_score(log_p, fit):
    """Score on the log-odds scale to preserve rankings at extreme probabilities."""
    return log_p @ np.asarray(fit["coefficients"]) + fit["intercept"]


def stack_oof(cases):
    """Fit on test-point labels from other development sources, then score each held-out source."""
    keep = [case.test & np.isfinite(case.log_p).all(axis=1) for case in cases]
    features = np.concatenate([case.log_p[rows] for case, rows in zip(cases, keep)])
    labels = np.concatenate([case.labels[rows] for case, rows in zip(cases, keep)])
    source = np.repeat([case.source for case in cases], [int(rows.sum()) for rows in keep])
    sources = sorted({case.source for case in cases})
    if len(sources) < 2 or set(source) != set(sources):
        raise ValueError("stacking requires two or more sources with finite test scores")
    predictions, logs = {}, []
    with threadpool_limits(limits=1, user_api="blas"):
        for held_out in sources:
            train = source != held_out
            fit = stack_fit(features[train], labels[train])
            for case in cases:
                if case.source == held_out:
                    predictions[case.sid] = stack_score(case.log_p, fit)
            logs.append(dict(held_out=held_out, train_sources=sorted(set(source[train])),
                             train_points=int(train.sum()), train_anomalies=int(labels[train].sum()),
                             test_points=int((~train).sum()), test_anomalies=int(labels[~train].sum()), **fit))
        final = stack_fit(features, labels)
    return predictions, logs, dict(sources=sources, points=len(labels), anomalies=int(labels.sum()), **final)


def reduce_cases(method, case, stack):
    if method == "max":
        return case.z.max(axis=1)
    if method == "mean":
        return case.z.mean(axis=1)
    if method == "rank-ext":
        return case.rank.max(axis=1)
    if method == "fuse_pmin":
        return case.log_p.max(axis=1) - np.log(case.log_p.shape[1])
    if method == "fuse_fisher":
        return 2 * case.log_p.sum(axis=1)
    if method == "fuse_stack":
        return stack[case.sid]
    raise ValueError(f"unknown fusion {method}")


def paired_difference(frames, candidate, comparator):
    matrix, _ = hc.score_tensor(frames, [candidate, comparator], 4, hc.SEEDS)
    paired = hc.matched_models(matrix, [0, 1])
    source_scores = hc.finite_mean(paired, axis=1)
    present = np.isfinite(source_scores[:, 0]).any(axis=1)
    pair_scores = source_scores[present]
    estimate = hc.scores_after_resample(pair_scores, axis=0)
    draws = hc.bootstrap_scores(pair_scores)
    delta = draws[:, 0] - draws[:, 1]
    seeds = hc.scores_after_resample(paired, axis=0)
    return dict(model=comparator, value=hc.number(estimate[0] - estimate[1]),
                ci95=hc.ci(delta, len(pair_scores)), sources=len(pair_scores),
                paired_candidate_pr_auc=hc.number(estimate[0]), paired_single_pr_auc=hc.number(estimate[1]),
                bootstrap_draws=len(delta), per_seed=[hc.number(value) for value in seeds[:, 0] - seeds[:, 1]])


def replay_comparators():
    singles = [json.loads(path.read_text()) for path in sorted(BASELINE.glob("rq4__*.json"))
               if not path.stem.endswith("_untrained")]
    best = max(singles, key=lambda report: report["pr_auc"]["value"])
    by_type = {kind: max(singles, key=lambda report: report["by_type_pr_auc"][kind])["model"]
               for kind in hc.SUBTYPES}
    return best, by_type


def oracle_records(inputs, scores, keys, by_type):
    types = {key: kind for kind, subtypes in hc.SUBTYPES.items() for key in subtypes}
    for sid in sorted(inputs):
        model = by_type[types[keys[sid]]]
        for seed in hc.SEEDS:
            window, raw = component(scores, sid, model, seed)
            yield sid, ("combined",), window, seed, raw


def fusion_candidates(inputs, scores, output):
    coefficients = dict(dataset=DATASET, method="fuse_stack", feature="negative_log_empirical_upper_tail",
                        solver="lbfgs", C=1.0, max_iter=1000, tol=1e-8, compositions={})
    folds = []
    for composition, members in COMPOSITIONS.items():
        fit_seeds = hc.SEEDS[:1] if all(model in hc.BASELINES for model in members) else hc.SEEDS
        cases_by_seed = {seed: calibrated_cases(inputs, scores, members, seed) for seed in fit_seeds}
        fits = {seed: stack_oof(cases) for seed, cases in cases_by_seed.items()}
        coefficients["compositions"][composition] = dict(members=members, seeds={})
        for seed in hc.SEEDS:
            fit_seed = seed if seed in fit_seeds else hc.SEEDS[0]
            _, seed_folds, final = fits[fit_seed]
            coefficients["compositions"][composition]["seeds"][str(seed)] = final
            folds.extend(dict(composition=composition, seed=seed, fit_seed=fit_seed, **row) for row in seed_folds)
        for method in METHODS:
            name = f"{composition}__{method}"
            records = []
            for seed in hc.SEEDS:
                fit_seed = seed if seed in fit_seeds else hc.SEEDS[0]
                stack = fits[fit_seed][0]
                records.extend((case.sid, ("combined",), case.window, seed, reduce_cases(method, case, stack))
                               for case in cases_by_seed[fit_seed])
            yield name, records, dict(composition=composition, members=members, method=method)
    write_json(output / "stack_coefficients.json", coefficients)
    write_json(output / "stack_cv.json", dict(dataset=DATASET, folds=folds))


def decision(report, frames, incumbent, fpr_limit, echo_limit, tests_passed):
    candidate = report["model"]
    contrast = paired_difference(frames, candidate, incumbent)
    guards = report["guards"]
    fpr = guards["FPR"]["value"]
    echo = guards["FPR_echo_7d"]["value"]
    better = sum(gain is not None and gain > 0 for gain in contrast["per_seed"])
    checks = dict(gain=contrast["value"] is not None and contrast["value"] >= .02,
                  seeds=better >= 2, normal_fpr=fpr is not None and fpr <= fpr_limit,
                  echo_fpr=echo is not None and echo <= echo_limit,
                  measurement=report["errors"] == 0, pytest=tests_passed is not None)
    return dict(verdict="keep" if all(checks.values()) else "revert", checks=checks, incumbent=incumbent,
                contrast=contrast, improved_seeds=better, normal_fpr_limit=fpr_limit, echo_fpr_limit=echo_limit,
                pytest_passed=tests_passed)


def append_decisions(path, rows):
    fields = ("id", "rq", "hypothesis", "change", "before", "after", "delta", "tests", "verdict", "note")
    with path.open("a+", newline="") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        prior = csv.DictReader(handle, delimiter="\t")
        if tuple(prior.fieldnames or ()) != fields:
            raise ValueError(f"unexpected columns in {path}")
        seen = {row["id"] for row in prior}
        fresh = [row for row in rows if row["id"] not in seen]
        buffer = io.StringIO(newline="")
        csv.DictWriter(buffer, fields, delimiter="\t", lineterminator="\n").writerows(fresh)
        handle.write(buffer.getvalue())
        handle.flush()


def decision_row(report):
    paired = report["best_single_delta"]
    decision = report["decision"]
    verdict = decision["verdict"]
    hypothesis = {
        "max": "표준화한 한 탐지기의 강한 반응이 약한 유형을 보완한다.",
        "mean": "여러 탐지기의 표준화 점수를 평균하면 약한 유형을 보완한다.",
        "rank-ext": "검증 최댓값 이후의 순위를 유지하면 약한 유형을 보완한다.",
        "fuse_pmin": "결합 전에 검증 꼬리 확률로 맞추면 극단 점수의 영향이 고르게 반영된다.",
        "fuse_fisher": "여러 탐지기의 중간 강도 신호가 함께 나오면 결합으로 보완된다.",
        "fuse_stack": "개발 원천에서 배운 가중치가 보지 않은 원천에서도 보완성을 살린다.",
        "oracle_type": "유형을 알고 최상 탐지기를 고를 때의 개발 참조치다.",
    }[report["fusion"]["method"]]
    notes = [f"95% CI={paired['ci95']}", f"oracle recovery={report['oracle_recovery']}"]
    if "checks" in decision:
        notes.append(f"incumbent={decision['incumbent']}")
        notes.append("failed=" + ",".join(name for name, passed in decision["checks"].items() if not passed))
    return dict(id=f"rq4__{report['model']}", rq=4, hypothesis=hypothesis, change=report["model"],
                before=round(paired["paired_single_pr_auc"], 8), after=round(paired["paired_candidate_pr_auc"], 8),
                delta=round(paired["value"], 8), tests=(f"pytest {decision['pytest_passed']} passed, "
                                                        f"measurement errors={report['errors']}"),
                verdict=verdict, note=" / ".join(notes))


def measure(score_workspace, output, baseline_frames, options, keys, tests_passed):
    best, type_models = replay_comparators()
    best_name = best["model"]
    models = sorted({*SINGLE_MODELS, best_name, *type_models.values()})
    folder = hc.DATA_ROOT / DATASET
    inputs = {sid: (entry, series) for sid, entry, series in hc.evaluate.evaluation_inputs(folder)
              if not hc.evaluate.zero_train_variance(hc.evaluate.normal_train(series))}
    scores = load_scores(score_workspace, inputs, models)
    events = hc.evaluate.read_events(folder)
    frames = dict(baseline_frames)
    for name in set(models) - frames.keys():
        records = [(sid, ("single",), window, seed, raw)
                   for sid in sorted(inputs) for seed in (hc.SEEDS[:1] if name in hc.BASELINES else hc.SEEDS)
                   for window, raw in [component(scores, sid, name, seed)]]
        frames[name] = point_frame(hc.evaluate.evaluate_records(DATASET, name, options, inputs, events, records), keys)
    oracle = "oracle_type"
    candidates = [(oracle, oracle_records(inputs, scores, keys, type_models),
                   dict(method=oracle, by_type_model=type_models))]
    incumbent = best_name
    reports = []
    echo_limit = .0323
    for name, records, metadata in chain(candidates, fusion_candidates(inputs, scores, output)):
        result = hc.evaluate.evaluate_records(DATASET, name, options, inputs, events, records)
        frames[name] = point_frame(result, keys)
        report = hc.report(frames, 0, {}, DATASET, name, 4, hc.SEEDS)
        report.update(learning_gain=None, fusion=metadata, best_single_delta=paired_difference(frames, name, best_name))
        for seed_report, gain in zip(report["per_seed"], report["best_single_delta"]["per_seed"]):
            seed_report.update(learning_gain=None, best_single_delta=gain)
        if name == oracle:
            oracle_gap = report["best_single_delta"]["value"]
            report["decision"] = dict(verdict="reference", pytest_passed=tests_passed)
        else:
            fpr_limit = report["best_no_training_guards"]["FPR"]["value"] + .01
            report["decision"] = decision(report, frames, incumbent, fpr_limit, echo_limit, tests_passed)
            if report["decision"]["verdict"] == "keep":
                incumbent = name
        report.update(oracle_gap=oracle_gap, oracle_recovery=(report["best_single_delta"]["value"] / oracle_gap
                                                              if oracle_gap > 0 else None))
        write_json(output / f"{name}.json", report)
        reports.append(report)
        LOG.info("%s: PR-AUC %.6f, delta %+.6f, %s", name, report["pr_auc"]["value"],
                 report["best_single_delta"]["value"], report["decision"]["verdict"])
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-workspace", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--decision-log", type=Path)
    parser.add_argument("--pytest-passed", type=int)
    args = parser.parse_args(argv)
    if args.decision_log is not None and (args.pytest_passed is None or args.pytest_passed < 1):
        parser.error("--decision-log requires the number of passing tests in --pytest-passed")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.output.mkdir(parents=True, exist_ok=True)
    frames, options, keys = verify_baselines(args.score_workspace, args.output)
    if args.verify_only:
        return 0
    reports = measure(args.score_workspace, args.output, frames, options, keys, args.pytest_passed)
    if args.decision_log is not None:
        append_decisions(args.decision_log, [decision_row(report) for report in reports])
    return int(any(report["errors"] for report in reports))


if __name__ == "__main__":
    from scripts.fusion_v3 import main

    raise SystemExit(main())
