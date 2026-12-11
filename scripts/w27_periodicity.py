"""Reproduce the frozen W27 exploratory analysis from stored P3 scores."""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import hc_measure as hc, p3_final as p3, stat_compare as stat
from scripts import stat_compare_verify as independent
from src.data import load_series
from src.run import MAX_WINDOW, safe_name

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

OUT = stat.OUT / "periodicity"
DEEP = ("lstm", "lstm_ae", "context_lstm_calendar")
MODELS = (*DEEP, *stat.NEW)
G1_MODELS = ("lstm", "stl_resid")
G1_COLUMNS = [f"{model}_g1_pr_auc" for model in G1_MODELS]
TARGET_TYPES = stat.TYPES
TYPE_BY_KEY = {key: kind for rq, kind in TARGET_TYPES.items() for key in hc.TARGETS[rq]}
SPLITS = {"dev": p3.DEV, "eval": p3.SYNTH}
WEAK_THRESHOLD = 0.50
OUTBOUNDS = ("outbound-10", "outbound-22")
CHECK_SOURCES = ("outbound-13", "aws_ac20cd")


def read_properties():
    source_info = json.loads((hc.DATA_ROOT / "source_split.json").read_text())["sources"]
    props = pd.DataFrame(source_info).rename(columns={
        "pool": "split", "stl_daily_strength": "s", "train_days": "d",
        "train_points": "n", "minutes": "interval_minutes", "acf_day": "daily_acf",
    }).set_index("source")
    props = props[["split", "s", "d", "n", "interval_minutes", "daily_acf", "family"]]
    # The source JSON retains the precision hidden by W16's printed table.
    w16 = (ROOT / "reports/w16_harness.md").read_text()
    seen = set()
    display_split = {"개발": "dev", "평가": "eval"}
    for line in w16.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        source = cells[0].strip("`")
        if len(cells) != 7 or cells[-1] not in display_split:
            continue
        minutes, days, acf, strength = map(float, cells[1:5])
        row = props.loc[source]
        if (row.split != display_split[cells[-1]] or row.interval_minutes != minutes
                or abs(row.d - days) > 0.005 + 1e-12
                or abs(row.daily_acf - acf) > 0.0005 + 1e-12
                or abs(row.s - strength) > 0.0005 + 1e-12):
            raise ValueError(f"{source}: source_split.json and W16 differ")
        seen.add(source)
    if seen != set(props.index) or props.groupby("split").size().to_dict() != {"dev": 11, "eval": 9}:
        raise ValueError("source coverage differs from W27 and W16")
    return props


def paired_type_scores(data, models):
    cases = [dict(row, **dict(zip(models, scores)))
             for row, scores in p3.pair_rows(data, models) if row["key"] in TYPE_BY_KEY]
    frame = pd.DataFrame(cases)
    types = []
    for rq, kind in TARGET_TYPES.items():
        means = {model: hc.scope_values(frame, rq, model)["target"] for model in models}
        by_seed = pd.DataFrame(means).dropna()
        by_source = by_seed.groupby(level="source").mean()
        by_source["type"] = kind
        types.append(by_source.reset_index().set_index(["source", "type"]))
    return pd.concat(types), frame


def collect(split, dataset, chosen, props):
    hc.require_access(dataset)
    # read_data reconstructs the P3 mixed score, for which it needs its baseline inputs.
    loaded = tuple(dict.fromkeys((*DEEP, *p3.fusion.COMPOSITIONS["mixed"])))
    config = hc.fit_config(dataset, loaded, hc.SEEDS)
    config["untrained"] = False
    data = p3.read_data(dataset, p3.RESULTS, config)
    if {entry["source"] for entry, _ in data.inputs.values()} != set(props.index[props.split == split]):
        raise ValueError(f"{dataset}: source coverage differs from source_split.json")
    for sid, (entry, series) in data.inputs.items():
        metadata = props.loc[entry["source"]]
        if entry["interval_minutes"] != metadata.interval_minutes or sum(series.splits == "train") != metadata.n:
            raise ValueError(f"{dataset}/{sid}: training or interval metadata differs")
        for model in stat.NEW:
            detector = stat.detector_score(model, entry, series, chosen[model])
            for seed in hc.SEEDS:
                data.scores[sid, model, seed] = detector

    six, six_rows = paired_type_scores(data, MODELS)
    two, two_rows = paired_type_scores(data, G1_MODELS)
    if not six.index.equals(two.index):
        raise ValueError(f"{dataset}: the two comparisons have different source/type coverage")
    if not six_rows[["series_id", "seed"]].equals(two_rows[["series_id", "seed"]]):
        raise ValueError(f"{dataset}: the compared series and seeds differ")
    out = six.rename(columns={name: f"{name}_pr_auc" for name in MODELS})
    out[G1_COLUMNS] = two[list(G1_MODELS)]
    out["g1"] = out[G1_COLUMNS[0]] - out[G1_COLUMNS[1]]
    out["g2"] = six[list(DEEP)].max(axis=1) - six[list(stat.NEW)].max(axis=1)
    coverage = dict(
        series=len(data.inputs), target_series=int(six_rows.series_id.nunique()),
        target_series_seed=len(six_rows),
        different_common_masks=int(six_rows.points.ne(two_rows.points).sum()),
        excluded_no_positive_g1=int(two_rows.positives.eq(0).sum()),
        excluded_no_positive_g2=int(six_rows.positives.eq(0).sum()),
        target_events={kind: int(six_rows.loc[six_rows.key.isin(hc.TARGETS[rq])]
                                 .drop_duplicates("series_id").events.sum())
                       for rq, kind in TARGET_TYPES.items()},
    )
    print(f"{split} ({dataset}): {len(out)} source/type rows; ",
          f"{coverage['target_series_seed']} target series/seed pairs; ",
          f"{coverage['different_common_masks']} different common test masks", sep="", flush=True)
    return out.join(props, on="source"), coverage


def manual_ap(labels, scores):
    """Sum recall increments times precision at each distinct score threshold."""
    order = np.argsort(-scores, kind="stable")
    ranked_scores = scores[order]
    boundaries = np.r_[np.flatnonzero(ranked_scores[:-1] != ranked_scores[1:]), len(order) - 1]
    hits = np.cumsum(labels[order])[boundaries]
    return float(np.sum(np.diff(hits, prepend=0) / hits[-1] * hits / (boundaries + 1)))


def check_source(source, split, chosen, sources):
    dataset = SPLITS[split]
    manifest = json.loads((hc.DATA_ROOT / dataset / "manifest.json").read_text())["series"]
    partitions = {}
    replica_gains = defaultdict(list)
    for entry in manifest:
        if entry["source"] != source:
            continue
        key = entry["injection_subtype"]
        if entry["injection_strength"] is not None:
            key += f":{entry['injection_strength']}"
        if key not in TYPE_BY_KEY:
            continue
        sid = entry["series_id"]
        series = load_series(hc.DATA_ROOT / dataset / "series" / f"{safe_name(sid)}.csv")
        minutes = entry["interval_minutes"]
        stat_window = min(MAX_WINDOW, max(2, math.ceil(int(chosen["stl_resid"][:-1]) * 60 / minutes)))
        baseline = independent.detector_score("stl_resid", series.values, series.splits, series.labels,
                                              stat_window, entry["period_daily"])
        lstm_window = min(MAX_WINDOW, math.ceil(int(hc.HORIZONS["lstm"][:-1]) * 60 / minutes))
        for seed in hc.SEEDS:
            path = p3.RESULTS / "scores" / dataset / "lstm" / f"w{lstm_window}" / f"seed{seed}.parquet"
            if path not in partitions:
                partitions[path] = pd.read_parquet(path).set_index(["series_id", "timestamp"]).raw
            lstm = partitions[path].loc[sid].reindex(series.timestamps).to_numpy()
            mask = (series.splits == "test") & np.isfinite(lstm) & np.isfinite(baseline)
            labels = series.labels[mask]
            if labels.any():
                gain = manual_ap(labels, lstm[mask]) - manual_ap(labels, baseline[mask])
                replica_gains[TYPE_BY_KEY[key], seed, key].append(gain)

    seed_gains = defaultdict(list)
    for (kind, seed, _), gains in replica_gains.items():
        seed_gains[kind, seed].append(np.mean(gains))
    type_gains = defaultdict(list)
    for (kind, _), gains in seed_gains.items():
        type_gains[kind].append(np.mean(gains))
    actual = {kind: float(np.mean(gains)) for kind, gains in type_gains.items()}
    expected = sources.loc[source, "g1"].to_dict()
    if actual.keys() != expected.keys():
        raise ValueError(f"{source}: independent g1 check has different type coverage")
    np.testing.assert_allclose(list(actual.values()), [expected[kind] for kind in actual], atol=1e-12, rtol=0)
    rows = {kind: dict(independent=value, csv=expected[kind]) for kind, value in actual.items()}
    rows["overall"] = dict(independent=float(np.mean(list(actual.values()))),
                           csv=float(np.mean(list(expected.values()))))
    return dict(split=split, source=source, results=rows,
                max_abs_difference=max(abs(r["independent"] - r["csv"]) for r in rows.values()))


def correlation(frame, x, gain):
    pairs = frame[[x, gain]].dropna()
    count = len(pairs)
    if count < 2 or pairs.nunique().min() < 2:
        return dict(value=None, ci95=[None, None], sources=count, valid_draws=0)
    observed = spearmanr(pairs[x], pairs[gain]).statistic
    picks = hc.sample_indices(count)
    ranks = rankdata(pairs.to_numpy()[picks], axis=1)
    centered = ranks - ranks.mean(axis=1, keepdims=True)
    numerator = (centered[:, :, 0] * centered[:, :, 1]).sum(axis=1)
    denominator = np.prod(np.linalg.norm(centered, axis=1), axis=1)
    valid = denominator > 0
    draws = np.clip(numerator[valid] / denominator[valid], -1, 1)
    return dict(value=float(observed), ci95=hc.ci(draws, count), sources=count, valid_draws=len(draws))


def periodicity_groups(frame, gain):
    groups = {"weak": frame[frame.s < WEAK_THRESHOLD], "strong": frame[frame.s >= WEAK_THRESHOLD]}
    return {name: dict(sources=len(rows), mean_gain=hc.number(rows[gain].mean()),
                       mean_best_pr_auc=hc.number(rows.best_pr_auc.mean()),
                       mean_train_days=hc.number(rows.d.mean()), mean_train_points=hc.number(rows.n.mean()),
                       median_train_days=hc.number(rows.d.median()),
                       median_train_points=hc.number(rows.n.median()),
                       intervals={str(k): int(v) for k, v in rows.interval_minutes.value_counts().items()})
            for name, rows in groups.items()}


def condition(value, operator, threshold):
    passed = False
    if value is not None and threshold is not None:
        value = float(value)
        passed = {"<": value < threshold, "<=": value <= threshold,
                  ">=": value >= threshold, ">": value > threshold}[operator]
    return dict(value=value, operator=operator, threshold=threshold, passed=passed)


def analyze(frame, gain):
    split_data = {"all": frame, **{split: frame[frame.split == split] for split in SPLITS}}
    rho = {split: {f"rho_{x}": correlation(rows, x, gain) for x in ("s", "d")}
           for split, rows in split_data.items()}
    groups = {split: periodicity_groups(rows, gain) for split, rows in split_data.items()}
    weak, strong = groups["all"]["weak"], groups["all"]["strong"]
    weak_gain, strong_gain = weak["mean_gain"], strong["mean_gain"]
    gap = weak_gain - strong_gain if weak_gain is not None and strong_gain is not None else None
    rho_s, rho_d = (rho["all"][f"rho_{key}"]["value"] for key in ("s", "d"))
    reference = frame[(frame.interval_minutes == 60) & (frame.s >= WEAK_THRESHOLD)]
    median = hc.number(reference[gain].median())
    d = condition(weak["mean_best_pr_auc"], "<", 0.30)
    a = {"rho_s": condition(rho_s, "<=", -0.30), "weak_minus_strong": condition(gap, ">=", 0.05)}
    by_source = frame.set_index("source")[gain]
    a.update({name: condition(by_source.get(name), ">", median) for name in OUTBOUNDS})
    c = {"rho_d": condition(rho_d, ">=", 0.30),
         "abs_rho_d_vs_abs_rho_s": condition(abs(rho_d) if rho_d is not None else None, ">",
                                             abs(rho_s) if rho_s is not None else None)}
    a_passed = all(item["passed"] for item in a.values())
    c["a_not_met"] = dict(value=a_passed, passed=not a_passed)
    c_passed = all(item["passed"] for item in c.values())
    steps = dict(D=dict(passed=d["passed"], conditions={"weak_mean_best_pr_auc": d}),
                 A=dict(passed=a_passed, conditions=a), C=dict(passed=c_passed, conditions=c))
    steps["B"] = dict(passed=not any(step["passed"] for step in steps.values()))
    verdict = next(code for code, step in steps.items() if step["passed"])
    return dict(verdict=verdict, rho=rho, groups=groups, weak_minus_strong=gap,
                strong_60min_reference=dict(sources=len(reference), median_gain=median), steps=steps)


def plot_gains(frame, x, xlabel, filename):
    colors = {5: "#007681", 30: "#7664a7", 60: "#b75823"}
    markers = {"dev": "o", "eval": "D"}
    fig, ax = plt.subplots(figsize=(8.4, 5.2), layout="constrained")
    ax.axhline(0, color="#7d8795", lw=1, zorder=1)
    if x == "s":
        ax.axvline(WEAK_THRESHOLD, color="#7d8795", ls="--", lw=1, zorder=1)
        ax.set_xlim(0, 1.02)
        ax.set_xticks(np.arange(0, 1.01, 0.1))
    for (split, minutes), group in frame.groupby(["split", "interval_minutes"]):
        ax.scatter(group[x], group.g1, marker=markers[split], color=colors[minutes],
                   s=62, edgecolors="white", linewidths=0.8, zorder=3)
    for name in OUTBOUNDS:
        row = frame.loc[name]
        offset = (8, -13) if name == "outbound-10" else (8, 8)
        ax.annotate(name, (row[x], row.g1), xytext=offset, textcoords="offset points",
                    fontsize=9, color="#472d21")
    ax.set(xlabel=xlabel, ylabel="PR-AUC difference (LSTM − STL residual)",
           title="LSTM gain by source")
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    split_legend = [Line2D([], [], ls="", marker=marker, color="#485468", label=split)
                    for split, marker in markers.items()]
    interval_legend = [Line2D([], [], ls="", marker="s", color=color, label=f"{minutes} min")
                       for minutes, color in colors.items()]
    ax.legend(handles=[*split_legend, *interval_legend], loc="upper right", ncols=3, frameon=False)
    fig.savefig(stat.OUT / "figures" / filename, dpi=180)
    plt.close(fig)


def main():
    for dataset in SPLITS.values():
        hc.require_access(dataset)
    props = read_properties()
    chosen = json.loads((stat.OUT / "dev_window_choice.json").read_text())["chosen"]
    frames, coverage = {}, {}
    for split, dataset in SPLITS.items():
        frames[split], coverage[split] = collect(split, dataset, chosen, props)
    sources = pd.concat(frames.values()).sort_index()
    numeric = ["g1", "g2", *(f"{model}_pr_auc" for model in MODELS)]
    overall = sources[numeric].groupby(level="source").mean().join(props)
    analyses = {}
    for scope, group in [("overall", overall), *((kind, sources.xs(kind, level="type"))
                                                 for kind in TARGET_TYPES.values())]:
        scored = group.assign(best_pr_auc=group[numeric[2:]].max(axis=1)).reset_index()
        analyses[scope] = {gain: analyze(scored, gain) for gain in ("g1", "g2")}
    primary = analyses["overall"]["g1"]

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "sources.csv"
    sources.to_csv(csv_path)
    exported = pd.read_csv(csv_path, index_col=["source", "type"])
    checks = [check_source(name, props.loc[name, "split"], chosen, exported) for name in CHECK_SOURCES]
    for check in checks:
        print(f"Independent {check['split']}/{check['source']}: "
              f"g1={check['results']['overall']['independent']:+.9f}; "
              f"max abs error={check['max_abs_difference']:.3g}", flush=True)
    summary = dict(verdict=primary["verdict"], primary="overall.g1", weak_threshold=WEAK_THRESHOLD,
                   bootstrap=dict(draws=hc.BOOTSTRAP_SAMPLES, seed=hc.BOOTSTRAP_SEED),
                   windows=dict(deep={model: hc.HORIZONS[model] for model in DEEP}, statistical=chosen),
                   coverage=coverage, analyses=analyses, independent_checks=checks)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (stat.OUT / "figures").mkdir(parents=True, exist_ok=True)
    plot_gains(overall, "s", "STL daily strength (training)", "gain_vs_periodicity.png")
    plot_gains(overall, "d", "Training duration (days)", "gain_vs_train_days.png")
    print(f"W27 overall.g1 verdict: {primary['verdict']}", flush=True)


if __name__ == "__main__":
    main()
