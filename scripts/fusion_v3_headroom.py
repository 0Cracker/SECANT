"""Measure event headroom and Contextual score ranks from stored synth_dev2 scores."""

import argparse
import json
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from scripts import fusion_v3 as fusion
from scripts import hc_measure as hc
from scripts.e4_combine import normalize
from src.run import write_json
from src.scoring import fit_thresholds

OUTPUT = fusion.OUTPUT / "headroom"
MODELS = tuple(dict.fromkeys(model for group in fusion.COMPOSITIONS.values() for model in group))
SCOPES = ("overall", *hc.SUBTYPES)
BUDGET = .01
REGIMES = ("validation_99", "one_percent_each", "one_percent_matched")
CONTEXT = "context_lstm_calendar"


@dataclass
class Case:
    sid: str
    source: str
    seed: int
    kind: str
    key: str
    normal: np.ndarray
    events: tuple[slice, ...]
    raw: np.ndarray
    log_p: np.ndarray
    val_alerts: np.ndarray
    z: np.ndarray


def load_cases(score_workspace):
    folder = hc.DATA_ROOT / fusion.DATASET
    inputs = {sid: (entry, series) for sid, entry, series in hc.evaluate.evaluation_inputs(folder)
              if not hc.evaluate.zero_train_variance(hc.evaluate.normal_train(series))}
    scores = fusion.load_scores(score_workspace, inputs, MODELS)
    events = hc.evaluate.read_events(folder)
    keys = hc.candidate_keys(fusion.DATASET)
    for sid, (entry, series) in sorted(inputs.items()):
        test = series.splits == "test"
        test_start = int(np.flatnonzero(test)[0])
        timeline = [event for event in events[sid] if test[event.start]]
        kinds = {event.anomaly_type for event in timeline}
        if len(kinds) != 1 or not test[test_start:].all() or any(not test[e.stop - 1] for e in timeline):
            raise ValueError(f"{sid}: expected one anomaly type in a contiguous test suffix")
        kind = kinds.pop()
        spans = tuple(slice(e.start - test_start, e.stop - test_start) for e in timeline)
        val = (series.splits == "val") & (series.labels == 0)
        normal = series.labels[test] == 0
        covered = np.zeros(len(normal), dtype=bool)
        for span in spans:
            covered[span] = True
        if not np.array_equal(covered, ~normal):
            raise ValueError(f"{sid}: test labels and event spans disagree")
        post_window = hc.evaluate.window_steps("24h", float(entry["interval_minutes"]))
        for seed in hc.SEEDS:
            columns = {model: fusion.component(scores, sid, model, seed)[1] for model in MODELS}
            raw = np.column_stack([columns[model][test] for model in MODELS])
            thresholds = fit_thresholds(pd.DataFrame(columns), series, post_window=post_window)
            if not np.isfinite(raw).all() or any(threshold is None for threshold in thresholds.values()):
                raise ValueError(f"{sid}/seed{seed}: comparison requires common score and threshold coverage")
            alerts = raw >= [thresholds[name] for name in MODELS]
            p_scores = np.column_stack([fusion.neg_log_p(columns[model], val)[test] for model in MODELS])
            z = np.column_stack([normalize(columns[model], val, "max")[test] for model in MODELS])
            yield Case(sid, entry["source"], seed, kind, keys[sid], normal, spans, raw, p_scores, alerts, z)


def budget_cutoff(normal_scores, budget=BUDGET):
    """Allocate at most floor(budget * N) alerts, keeping boundary ties together."""
    limit = int(np.floor(budget * len(normal_scores)))
    below_cut = len(normal_scores) - limit - 1
    boundary = np.partition(normal_scores, below_cut)[below_cut]
    return float(np.nextafter(boundary, np.inf))


def event_hits(alerts, spans):
    return np.stack([alerts[span].any(axis=0) for span in spans])


def contingency(left, right):
    a_only = int((left & ~right).sum())
    b_only = int((right & ~left).sum())
    both = int((left & right).sum())
    neither = int((~left & ~right).sum())
    total = len(left)
    return dict(a_only=a_only, b_only=b_only, both=both, neither=neither,
                a_recall=(a_only + both) / total, b_recall=(b_only + both) / total,
                union_recall=1 - neither / total, one_only_fraction=(a_only + b_only) / total)


def measure_seed(cases, seed):
    cases = [case for case in cases if case.seed == seed]
    budget_pool = np.concatenate([case.log_p[case.normal] for case in cases])
    columns = {group: [MODELS.index(model) for model in members] for group, members in fusion.COMPOSITIONS.items()}
    model_cutoffs = np.array([budget_cutoff(values) for values in budget_pool.T])
    # A common -log(p) cutoff on the OR uses exactly the existing fuse_pmin ranking.
    union_cutoffs = {group: budget_cutoff(budget_pool[:, col].max(axis=1)) for group, col in columns.items()}
    by_scope, pairs = [], []
    for scope in SCOPES:
        selected = [c for c in cases if scope in ("overall", c.kind)]
        normal_points = sum(int(c.normal.sum()) for c in selected)
        total_events = sum(len(c.events) for c in selected)
        alerts_by_regime = {
            "validation_99": [case.val_alerts for case in selected],
            "one_percent_each": [case.log_p >= model_cutoffs for case in selected],
        }
        for regime in REGIMES:
            single_mode = "one_percent_each" if regime == "one_percent_matched" else regime
            member_alerts = alerts_by_regime[single_mode]
            hits = np.concatenate([event_hits(alerts, case.events)
                                   for case, alerts in zip(selected, member_alerts)])
            false_alerts = sum(alerts[case.normal].sum(axis=0) for case, alerts in zip(selected, member_alerts))
            if scope == "Contextual" and regime != "one_percent_matched":
                for i, j in combinations(range(len(MODELS)), 2):
                    pairs.append(dict(seed=seed, regime=regime, events=total_events,
                                      model_a=MODELS[i], model_b=MODELS[j], **contingency(hits[:, i], hits[:, j])))
            singles = {model: dict(detected=int(hits[:, j].sum()), false_alerts=int(false_alerts[j]))
                       for j, model in enumerate(MODELS)}
            for group, col in columns.items():
                if regime == "one_percent_matched":
                    union = [case.log_p[:, col].max(axis=1) >= union_cutoffs[group] for case in selected]
                    detected = sum(event_hits(alerts, case.events).sum() for case, alerts in zip(selected, union))
                else:
                    union = [alert[:, col].any(axis=1) for alert in member_alerts]
                    detected = hits[:, col].any(axis=1).sum()
                union_false = sum(alert[case.normal].sum() for case, alert in zip(selected, union))
                by_scope.append(dict(seed=seed, regime=regime, composition=group, scope=scope,
                                     events=total_events, normal_points=normal_points, singles=singles,
                                     union=dict(detected=int(detected), false_alerts=int(union_false))))
    cutoffs = dict(seed=seed, normal_points=len(budget_pool), singles=dict(zip(MODELS, model_cutoffs.tolist())),
                   unions=union_cutoffs)
    return by_scope, pairs, cutoffs


def mean_rate(rows, model, numer, denom):
    counts = [row["union"][numer] if model == "union" else row["singles"][model][numer] for row in rows]
    rate = float(np.mean([count / row[denom] for count, row in zip(counts, rows)]))
    return rate, float(np.mean(counts))


def summarize_headroom(raw):
    summary = []
    for regime in REGIMES:
        for group, members in fusion.COMPOSITIONS.items():
            for scope in SCOPES:
                rows = [row for row in raw if (row["regime"], row["composition"], row["scope"]) ==
                        (regime, group, scope)]
                results = {}
                for model in (*MODELS, "union"):
                    recall, detected = mean_rate(rows, model, "detected", "events")
                    fpr, false_alerts = mean_rate(rows, model, "false_alerts", "normal_points")
                    results[model] = dict(recall=recall, fpr=fpr, detected_mean=detected,
                                          false_alerts_mean=false_alerts)
                best = min(members, key=lambda model: (-results[model]["recall"], model))
                best_all = min(MODELS, key=lambda model: (-results[model]["recall"], model))
                union = results["union"]
                single = results[best]
                summary.append(dict(regime=regime, composition=group, scope=scope,
                                    events=rows[0]["events"], normal_points=rows[0]["normal_points"],
                                    best_single=dict(model=best, **single),
                                    best_across_models=dict(model=best_all, **results[best_all]),
                                    union=union, recall_delta=union["recall"] - single["recall"],
                                    fpr_delta=union["fpr"] - single["fpr"]))
    return summary


def percentile_against_reference(scores, reference):
    """Fraction of reference scores below a value, with ties worth half."""
    ordered = np.sort(reference)
    below = np.searchsorted(ordered, scores, side="left")
    above = np.searchsorted(ordered, scores, side="right")
    return (below + above) / (2 * len(ordered))


def precision_at_positives(scores, labels):
    """Precision at each positive score's inclusive threshold, including all ties."""
    positive = scores[labels]
    predicted = len(scores) - np.searchsorted(np.sort(scores), positive, side="left")
    correct = len(positive) - np.searchsorted(np.sort(positive), positive, side="left")
    return correct / predicted


def context_dilution(cases):
    mixed = fusion.COMPOSITIONS["mixed"]
    col = [MODELS.index(model) for model in mixed]
    context_i = MODELS.index(CONTEXT)
    other_cols = [i for i in col if i != context_i]
    others = [MODELS[i] for i in other_cols]
    moves = {"fuse_fisher": [], "mean": []}
    normal_moves = {method: [] for method in moves}
    contrasts = {"calibration": ("raw", "calibrated"), "fisher_after_calibration": ("calibrated", "fuse_fisher"),
                 "fisher_total": ("raw", "fuse_fisher"), "mean_total": ("raw", "mean")}
    high_counts, case_metrics = [], []
    for case in cases:
        if case.kind != "Contextual":
            continue
        labels = ~case.normal
        base = case.log_p[:, context_i]
        scores = dict(raw=case.raw[:, context_i], calibrated=base,
                      fuse_fisher=2 * case.log_p[:, col].sum(axis=1), mean=case.z[:, col].mean(axis=1))
        values = {name: float(average_precision_score(labels, score)) for name, score in scores.items()}
        precision = {name: precision_at_positives(score, labels) for name, score in scores.items()}
        for name, (before, after) in contrasts.items():
            delta = precision[after] - precision[before]
            values[f"{name}_gains"] = np.maximum(delta, 0).mean()
            values[f"{name}_losses"] = np.minimum(delta, 0).mean()
        case_metrics.append(dict(source=case.source, seed=case.seed, key=case.key, **values))
        base_rank = (rankdata(base, method="average") - .5) / len(base)
        base_normal = percentile_against_reference(base[labels], base[case.normal])
        for method in moves:
            score = scores[method]
            rank = (rankdata(score, method="average") - .5) / len(score)
            moves[method].append((base_rank[labels] - rank[labels]) * 100)
            after = percentile_against_reference(score[labels], score[case.normal])
            normal_moves[method].append((base_normal - after) * 100)
        high_counts.append(case.log_p[case.normal] >= -np.log(BUDGET))
    high = np.concatenate(high_counts)
    any_other = high[:, other_cols].any(axis=1)
    low_calendar = ~high[:, context_i]
    aggregates = pd.DataFrame(case_metrics).groupby(["source", "seed", "key"], sort=True).mean()
    means = aggregates.groupby(level=["source", "seed"]).mean().groupby(level="source").mean().mean()
    ranking = {}
    for method, chunks in moves.items():
        shift = np.concatenate(chunks)
        normal_shift = np.concatenate(normal_moves[method])
        ranking[method] = dict(anomaly_points=len(shift), median_drop_percentile_points=float(np.median(shift)),
                               median_drop_against_normals_pp=float(np.median(normal_shift)),
                               fraction_lower=float(np.mean(shift > 0)), fraction_higher=float(np.mean(shift < 0)),
                               mean_drop_percentile_points=float(shift.mean()),
                               fraction_losing_position_against_normals=float(np.mean(normal_shift > 0)))
    precision_changes = {}
    for name, (before, after) in contrasts.items():
        gains, losses = float(means[f"{name}_gains"]), float(means[f"{name}_losses"])
        delta = float(means[after] - means[before])
        if not np.isclose(gains + losses, delta, rtol=0, atol=1e-12):
            raise ValueError(f"{name}: positive precision contributions do not reconstruct AP change")
        precision_changes[name] = dict(before=before, after=after, gains=gains, losses=losses, net=delta)
    return dict(normal_points=len(high), context_pr_auc=means[["raw", "calibrated", *moves]].to_dict(),
                rankings=ranking, precision_contributions=precision_changes,
                other_normal_high_fractions={name: float(high[:, i].mean()) for name, i in zip(others, other_cols)},
                any_other_high_fraction=float(any_other.mean()), calendar_high_fraction=float(high[:, context_i].mean()),
                any_other_high_and_calendar_low_fraction=float((any_other & low_calendar).mean()),
                any_other_high_given_calendar_low=float(any_other[low_calendar].mean()),
                normal_high_threshold_neg_log_p=float(-np.log(BUDGET)))


def verify_w18(dilution):
    refs = {"raw": fusion.BASELINE / "rq4__context_lstm_calendar.json",
            "fuse_fisher": fusion.OUTPUT / "mixed__fuse_fisher.json",
            "mean": fusion.OUTPUT / "mixed__mean.json"}
    for metric, path in refs.items():
        expected = json.loads(path.read_text())["by_type_pr_auc"]["Contextual"]
        if not np.isclose(dilution["context_pr_auc"][metric], expected, rtol=0, atol=1e-12):
            raise ValueError(f"{metric}: Contextual average precision differs from {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-workspace", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    cases = list(load_cases(args.score_workspace))
    raw, pairs, cutoffs = [], [], []
    for seed in hc.SEEDS:
        seed_rows, seed_pairs, cutoff = measure_seed(cases, seed)
        raw.extend(seed_rows)
        pairs.extend(seed_pairs)
        cutoffs.append(cutoff)
    summary = summarize_headroom(raw)
    for row in summary:
        if row["scope"] == "overall" and row["regime"] == "one_percent_matched":
            if row["union"]["fpr"] > BUDGET or row["best_single"]["fpr"] > BUDGET:
                raise ValueError("matched normal alert budget exceeded")
    dilution = context_dilution(cases)
    verify_w18(dilution)
    meta = dict(dataset=fusion.DATASET, seeds=list(hc.SEEDS), compositions=fusion.COMPOSITIONS)
    pair_means = (pd.DataFrame(pairs).groupby(["regime", "model_a", "model_b"], as_index=False)
                  .mean(numeric_only=True).drop(columns="seed"))
    write_json(args.output / "event_headroom.json",
               dict(meta, budget=BUDGET, cutoffs_by_seed=cutoffs, summary=summary, by_seed=raw))
    write_json(args.output / "contextual_pairs.json",
               dict(meta, summary=pair_means.to_dict("records"), by_seed=pairs))
    write_json(args.output / "contextual_dilution.json",
               dict(meta, w18_context_pr_auc_reproduced=True, **dilution))
    print(f"W18b wrote three JSON files to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
