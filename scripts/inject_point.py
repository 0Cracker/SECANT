"""Generate, verify, and summarize the frozen SECANT Point-strength experiment."""

import argparse
import csv
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval"
EDA = ROOT / "eda" / "synth" / "point_sweep"
FROZEN = EDA / "frozen.json"
DATASET = "synth_point"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables" / "e1_point"
METRICS = ["PR-AUC", "Event Recall"]
SWEEP = ["subtype", "strength"]


def clean_source(source, entry, reference_path, v2):
    ref = v2["Reference"](v2["ORIGINS"]["read_source"](source))
    clean, _ = v2["build_case"](ref, entry["series_id"], [])
    observed = pd.read_csv(reference_path, converters={"value": float})
    unchanged = observed.label.eq(0).to_numpy()
    if (len(observed) != len(clean) or ref.test_start != entry["test_start"]
            or ref.train_stop != entry["train_stop"] or ref.source.minutes != entry["interval_minutes"]
            or not clean.timestamp.eq(pd.to_datetime(observed.timestamp, utc=True)).all()
            or not clean.split.equals(observed.split)
            or not np.array_equal(clean.value[unchanged], observed.value[unchanged])):
        raise ValueError(f"{source}: clean source differs from synth_eval outside existing events")
    old_prefix = b"".join(reference_path.read_bytes().splitlines(keepends=True)[:ref.test_start + 1])
    new_prefix = clean.iloc[:ref.test_start].to_csv(index=False).encode()
    if old_prefix != new_prefix:
        raise ValueError(f"{source}: clean train/val serialization differs from synth_eval")
    return ref, clean, old_prefix


def prior_mean(values, steps):
    return pd.Series(values).shift(1).rolling(steps).mean().to_numpy()


def local_values(values, means, k, scale, low, high, signs):
    preferred = means + signs * k * scale
    opposite = means - signs * k * scale
    preferred_ok = (preferred >= low) & (preferred <= high) & (preferred != values)
    opposite_ok = (opposite >= low) & (opposite <= high) & (opposite != values)
    desired = np.where(preferred_ok, preferred, np.where(opposite_ok, opposite, np.nan))
    outside = ((preferred < low) | (preferred > high)) & ((opposite < low) | (opposite > high))
    return desired, outside, ~preferred_ok & opposite_ok


def allocate(test_positions, feasible, used, count, seed, replica, interval, spec):
    rng = np.random.default_rng([seed, replica])
    min_gap = spec["min_spacing_hours"] * 60
    echo_centers = [hour * 60 for hour in spec["echo_offsets_hours"]]
    echo_radius = spec["echo_half_width_hours"] * 60
    best = []
    for _ in range(spec["placement_attempts"]):
        selected = []
        for index in rng.permutation(test_positions):
            if not feasible[index] or index in used:
                continue
            gaps = [abs(index - earlier) * interval for earlier in selected]
            if any(gap < min_gap or any(abs(gap - echo) <= echo_radius for echo in echo_centers)
                   for gap in gaps):
                continue
            selected.append(int(index))
            if len(selected) == count:
                return sorted(selected)
        if len(selected) > len(best):
            best = selected
    return sorted(best)


def build_series(source, entry, clean, prefix, ref, spec, v2, output):
    seed = spec["source_seeds"][source]
    replicas = spec["replicates"].get(source, 1)
    quota, remainder = divmod(spec["events_per_source"], replicas)
    if remainder:
        raise ValueError(f"{source}: quota is not divisible by the number of variants")
    interval = entry["interval_minutes"]
    values = ref.values
    train = values[:ref.train_stop]
    test = np.arange(ref.test_start, len(values))
    window = spec["window_hours"] * 60 // interval
    means = prior_mean(values, window)
    residual = (values - means)[window:ref.train_stop]
    sigma = float(train.std(ddof=spec["train_sigma_ddof"]))
    local_sigma = float(spec["mad_scale"] * np.median(np.abs(residual - np.median(residual))))
    low, high = map(float, np.quantile(train, spec["train_normal_quantiles"]))
    signs = np.random.default_rng(seed).choice([-1, 1], size=len(values))
    scales = dict(sigma=sigma, sigma_local=local_sigma, train_q01=low, train_q99=high, window_steps=window)
    if sigma <= 0 or local_sigma <= 0:
        raise ValueError(f"{source}: a frozen strength scale is zero")
    for subtype, strengths in spec["strengths"].items():
        for strength in strengths:
            if subtype == "local_spike":
                desired, outside, flipped = local_values(values, means, strength, local_sigma, low, high, signs)
            else:
                desired = np.maximum(values, high) + strength * sigma
                outside = flipped = np.zeros(len(values), dtype=bool)
            feasible = np.isfinite(desired) & (desired != values)
            skips = [dict(source=source, subtype=subtype, strength=strength, index=int(index),
                          timestamp=clean.timestamp.iat[index], original=values[index],
                          previous_mean=means[index], train_q01=low, train_q99=high,
                          reason="both_signs_outside_train_range" if outside[index] else "no_distinct_in_range_value")
                     for index in test[~feasible[test]]]
            used = set()
            for replica in range(1, replicas + 1):
                sid = f"{source}__{subtype}__k{strength}"
                if replicas > 1:
                    sid += f"__r{replica}"
                positions = allocate(test, feasible, used, quota, seed, replica, interval, spec)
                if not positions:
                    raise ValueError(f"{sid}: no feasible event positions")
                used.update(positions)
                selected = []
                for index in positions:
                    params = dict(strength=strength, length_samples=spec["event_samples"],
                                  original_value=float(values[index]), injected_value=float(desired[index]), **scales)
                    if subtype == "local_spike":
                        params.update(previous_mean=float(means[index]), direction=1 if desired[index] > means[index] else -1)
                    item = v2["Candidate"](index, index + spec["event_samples"], desired[index:index + 1], params)
                    selected.append(("global_spike", item, seed))
                # v2 knows the Point schema, whose subtype is then specialized here.
                frame, events = v2["build_case"](ref, sid, selected)
                frame.loc[positions, "subtype"] = subtype
                for event in events:
                    event["subtype"] = subtype
                output.joinpath(sid + ".csv").write_bytes(prefix + frame.iloc[ref.test_start:].to_csv(
                    index=False, header=False).encode())
                scores = {row["detector"]: row for row in v2["V1"]["score_case"](
                    frame, ref, ref.clean, events, ref.test_start, len(values), score_fn=v2["scores_v2"])}
                gate = scores["moving_average"]
                passed, _ = v2["gate"]("global_spike", scores)
                gate_limits = spec["point_gate"]
                expected_gate = gate["pr_auc"] >= gate_limits["pr_auc"] and gate["event_recall"] >= gate_limits["event_recall"]
                if passed != expected_gate or gate["threshold"] != np.quantile(
                        ref.clean["moving_average"][ref.train_stop:ref.test_start], spec["val_threshold_quantile"]):
                    raise ValueError("Point gate and frozen parameters differ")
                metadata = {key: value for key, value in entry.items() if key not in ("type_gate_passed", "development_stop")}
                metadata.update(series_id=sid, seed=seed, injection_subtype=subtype, injection_strength=strength,
                                replicate=replica, test_anomaly_points=len(events),
                                fit_reference_series=entry["series_id"], fit_sha256=hashlib.sha256(prefix).hexdigest())
                measurement = dict(source=source, series_id=sid, subtype=subtype, strength=strength,
                                   replicate=replica, events=len(events), quota=quota, test_positions=len(test),
                                   skipped_outside_range=int(outside[test].sum()),
                                   skipped_without_value=len(skips), flipped_feasible=int(flipped[test].sum()),
                                   passed=passed, **scales, **gate)
                yield metadata, events, measurement, skips if replica == 1 else []


def generate():
    spec = json.loads(FROZEN.read_text())
    source_dir = EVAL / spec["fit_dataset"]
    reference = json.loads((source_dir / "manifest.json").read_text())
    entries = {entry["source"]: entry for entry in reference["series"] if entry.get("primary")
               and entry["series_id"].endswith("__" + spec["reference_variant"])}
    if entries.keys() != spec["source_seeds"].keys():
        raise ValueError("Frozen sources differ from the six primary synth_eval references")
    previous_seeds = {seed for dataset in ("synth_dev", "synth_eval", "synth_mixed")
                      for seed in json.loads((EVAL / dataset / "manifest.json").read_text())["seeds"]}
    seeds = list(spec["source_seeds"].values())
    if previous_seeds.intersection(seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Frozen injection seeds must be distinct and unused")
    v2 = runpy.run_path(str(ROOT / "scripts" / "inject_v2.py"))
    folder = EVAL / DATASET
    output = folder / "series"
    output.mkdir(parents=True, exist_ok=True)
    metadata, events, measurements, skips = [], [], [], []
    for source, entry in sorted(entries.items()):
        reference_path = source_dir / "series" / (entry["series_id"] + ".csv")
        ref, clean, prefix = clean_source(source, entry, reference_path, v2)
        for case, placed, measurement, skipped in build_series(source, entry, clean, prefix, ref, spec, v2, output):
            metadata.append(case)
            events.extend(placed)
            measurements.append(measurement)
            skips.extend(skipped)
    if {path.stem for path in output.glob("*.csv")} != {entry["series_id"] for entry in metadata}:
        raise ValueError("Unexpected series files in the generated dataset")
    pd.DataFrame(events, columns=v2["EVENT_COLUMNS"]).to_csv(folder / "events.csv", index=False)
    pd.DataFrame(measurements).to_csv(EDA / "gate_by_series.csv", index=False)
    pd.DataFrame(skips).to_csv(EDA / "skipped_positions.csv", index=False)
    manifest = dict(dataset=DATASET, generator="scripts/inject_point.py", version=spec["version"],
                    seeds=seeds, fit_group_shared_with=spec["fit_dataset"], series=metadata,
                    frozen_parameters=str(FROZEN.relative_to(ROOT)),
                    frozen_sha256=hashlib.sha256(FROZEN.read_bytes()).hexdigest())
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    counts = pd.DataFrame(measurements).pivot_table(index=["subtype", "strength"], columns="source",
                                                    values="events", aggfunc="sum")
    print(counts.assign(total=counts.sum(axis=1)).to_string())
    print(f"{len(metadata)} series, {len(events)} events, {len(skips)} infeasible positions")


def verify_data(spec, manifest):
    from src.run import train_val_bytes

    folder = EVAL / DATASET
    cases = {row["series_id"]: row for row in manifest["series"]}
    events = pd.read_csv(folder / "events.csv")
    annotations = []
    for sid, group in events.groupby("series_id", sort=True):
        entry = cases[sid]
        reference = EVAL / spec["fit_dataset"] / "series" / (entry["fit_reference_series"] + ".csv")
        path = folder / "series" / (sid + ".csv")
        prefix = train_val_bytes(path.read_bytes())
        assert prefix == train_val_bytes(reference.read_bytes())
        assert hashlib.sha256(prefix).hexdigest() == entry["fit_sha256"]
        assert entry["fit_group"] == entry["source"]
        subtype, strength = entry["injection_subtype"], entry["injection_strength"]
        series = pd.read_csv(path)
        positions = group.start.to_numpy()
        params = pd.DataFrame(group.params.map(json.loads).tolist())
        assert entry["test_start"] <= positions.min() <= positions.max() < entry["test_stop"]
        assert group.stop.sub(group.start).eq(spec["event_samples"]).all()
        assert group.subtype.eq(subtype).all() and params.strength.eq(strength).all()
        assert group.seed.eq(entry["seed"]).all()
        gaps = (positions[:, None] - positions)[np.tril_indices(len(positions), -1)] * entry["interval_minutes"]
        assert (gaps >= spec["min_spacing_hours"] * 60).all()
        for hours in spec["echo_offsets_hours"]:
            assert (np.abs(gaps - hours * 60) > spec["echo_half_width_hours"] * 60).all()
        values = series.value.to_numpy()
        np.testing.assert_allclose(values[positions], params.injected_value, rtol=1e-14, atol=1e-14)
        train = values[:entry["train_stop"]]
        low, high = np.quantile(train, spec["train_normal_quantiles"])
        if subtype == "global_spike":
            expected = np.maximum(params.original_value, high) + strength * train.std(ddof=spec["train_sigma_ddof"])
        else:
            steps = spec["window_hours"] * 60 // entry["interval_minutes"]
            means = prior_mean(values, steps)
            residuals = (values - means)[steps:entry["train_stop"]]
            scale = spec["mad_scale"] * np.median(np.abs(residuals - np.median(residuals)))
            expected = means[positions] + params.direction * strength * scale
            assert ((values[positions] >= low) & (values[positions] <= high)).all()
        np.testing.assert_allclose(values[positions], expected, rtol=1e-12, atol=1e-12)
        annotations.extend((entry["source"], subtype, strength, position) for position in positions)
    counts = pd.DataFrame(annotations, columns=["source", *SWEEP, "position"])
    assert len(cases) == events.series_id.nunique()
    assert not counts.duplicated().any()
    quotas = counts.groupby(["source", *SWEEP]).size()
    assert len(quotas) == len(spec["source_seeds"]) * sum(map(len, spec["strengths"].values()))
    assert (quotas == spec["events_per_source"]).all()
    print(f"PASS generation: {len(cases)} byte-identical train/val prefixes; {len(events)} events with verified strength and placement; {len(quotas)} quotas")


def verify_fits(spec, config):
    from src.models import LEARNED_MODELS
    from src.run import jobs_for

    fields = ["fit_sha256", "settings", "best_epoch", "initial_val_loss", "history", "initial_train_loss",
              "best_train_loss", "train_windows", "val_windows", "train_batch_size", "updates_per_epoch", "stop_reason"]
    old_scores = RESULTS / "scores" / spec["fit_dataset"]
    old_table = RESULTS / "tables" / "e1_e3" / "validation_fits.csv"
    with old_table.open(newline="") as handle:
        recorded = {(row["model"], row["fit_group"], int(row["window"]), int(row["seed"])): row
                    for row in csv.DictReader(handle) if row["dataset"] == spec["fit_dataset"]}
    root = RESULTS / "scores" / DATASET
    jobs, _, _ = jobs_for(config, EVAL, RESULTS)
    expected = {(job.model, job.group, job.settings.window, job.settings.seed)
                for job in jobs if job.base in LEARNED_MODELS}
    rows = []
    for path in sorted(root.glob("*/w*/seed*.json")):
        prior = {row["fit_group"]: row for row in json.loads((old_scores / path.relative_to(root)).read_text())["groups"]}
        for new in json.loads(path.read_text())["groups"]:
            if "history" not in new:
                continue
            old = prior[new["fit_group"]]
            best_epoch = new["best_epoch"]
            window, seed = new["settings"]["window"], new["settings"]["seed"]
            val_loss = new["history"][best_epoch - 1]["val_loss"] if best_epoch else None
            old_epoch = old["best_epoch"]
            old_loss = old["history"][old_epoch - 1]["val_loss"] if old_epoch else None
            differs = [field for field in fields if new[field] != old[field]]
            if not new["untrained"]:
                row = recorded[(new["model"], new["fit_group"], window, seed)]
                if float(row["val_loss"]) != val_loss or int(float(row["best_epoch"])) != best_epoch:
                    differs.append("validation_fits_csv")
            rows.append(dict(model=new["model"], fit_group=new["fit_group"], window=window, seed=seed,
                             device=new["device"], untrained=new["untrained"], fit_sha256=new["fit_sha256"],
                             best_epoch=best_epoch, reference_best_epoch=old_epoch, val_loss=val_loss,
                             reference_val_loss=old_loss, initial_val_loss=new["initial_val_loss"],
                             reference_initial_val_loss=old["initial_val_loss"],
                             differing_fields=";".join(differs), exact=not differs))
    verification = pd.DataFrame(rows)
    verification.to_csv(EDA / "fit_determinism.csv", index=False)
    actual = set(verification[["model", "fit_group", "window", "seed"]].itertuples(index=False, name=None))
    if actual != expected or len(actual) != len(verification):
        raise ValueError(f"Unexpected group coverage: missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")
    for untrained, group in verification.groupby("untrained"):
        print(f"{'Untrained' if untrained else 'Trained'}: {group.exact.sum()}/{len(group)} exact fit records")
    if verification.empty or not verification.exact.all():
        raise ValueError("Some fit records differ or are missing; see fit_determinism.csv")


def size_metrics(manifest, config):
    from scripts.evaluate import bootstrap_means

    per_series = pd.read_csv(TABLES / "per_series.csv").query("scope == 'overall' and aggregation == 'point'")
    cases = pd.DataFrame(manifest["series"])[["series_id", "injection_subtype", "injection_strength"]]
    point = per_series.merge(cases.rename(columns={"injection_subtype": "subtype", "injection_strength": "strength"}),
                             on="series_id", validate="many_to_one")
    options = config["evaluation"]
    bootstrap = (options["bootstrap_samples"], options["bootstrap_seed"])
    keys = [*SWEEP, "model", "horizon"]
    estimates = []
    for values, frame in point.groupby(keys, sort=True):
        by_source = frame.groupby("source", sort=True)[METRICS].mean()
        means, bounds, counts = bootstrap_means(by_source.to_numpy(), *bootstrap)
        available = frame[frame["Event Recall"].notna()]
        detected = int(np.rint((available["Event Recall"] * available.events).sum()))
        sizes = dict(events=int(frame.drop_duplicates("series_id").events.sum()), seeds=frame.seed.nunique(),
                     series=frame.series_id.nunique(), threshold_events=int(available.events.sum()), detected=detected)
        for i, metric in enumerate(METRICS):
            estimates.append(dict(zip(keys, values), metric=metric, estimate=means[i], ci_low=bounds[0, i],
                                  ci_high=bounds[1, i], sources=int(counts[i]), **sizes))
    contrasts = []
    trained = sorted(model.removesuffix("_untrained") for model in point.model.unique() if model.endswith("_untrained"))
    match = ["source", "series_id", "seed", *SWEEP]
    for left, right in [(model, model + "_untrained") for model in trained] + [("lstm", "moving_average")]:
        first, second = (point[point.model.eq(model)] for model in (left, right))
        if right == "moving_average":
            second = pd.concat([second.assign(seed=seed) for seed in sorted(first.seed.unique())])
        pairs = first[match + METRICS].merge(second[match + METRICS], on=match, suffixes=("_left", "_right"),
                                             validate="one_to_one", how="outer", indicator=True)
        if not pairs._merge.eq("both").all():
            raise ValueError(f"{left}/{right}: point sweep score pairs differ")
        for (subtype, strength), frame in pairs.groupby(SWEEP, sort=True):
            for metric in METRICS:
                difference = frame[metric + "_left"] - frame[metric + "_right"]
                by_source = difference.groupby(frame.source, sort=True).mean()
                means, bounds, counts = bootstrap_means(by_source.to_numpy()[:, None], *bootstrap)
                per_seed = difference.groupby([frame.seed, frame.source], sort=True).mean().groupby(level=0).mean()
                contrasts.append(dict(subtype=subtype, strength=strength, left=left, right=right, metric=metric,
                                      delta=means[0], ci_low=bounds[0, 0], ci_high=bounds[1, 0], sources=int(counts[0]),
                                      series_seed_pairs=int(difference.count()), seed_sd=per_seed.std(),
                                      **{f"seed{seed}": shift for seed, shift in per_seed.items()}))
    return pd.DataFrame(estimates), pd.DataFrame(contrasts)


def plot_size_curves(estimates, config):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    family = FontProperties(fname=findfont(FontProperties(family=["Apple SD Gothic Neo", "Noto Sans CJK KR",
                                                                  "DejaVu Sans"]))).get_name()
    plt.rcParams.update({"font.family": family, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.hashsalt": "secant-e1-point"})
    palette = {"global_spike": "#16697a", "local_spike": "#b54a1e"}
    models = [model if isinstance(model, str) else model["id"] for model in config["models"]]
    figure, axes = plt.subplots(3, 3, figsize=(11, 8.5), sharex=True, sharey=True)
    figure.subplots_adjust(left=.095, right=.975, bottom=.17, top=.88, wspace=.17, hspace=.31)
    figure.text(.095, .95, "개별 이상 주입 강도별 탐지율", fontsize=18, weight="bold")
    figure.text(.095, .92, "시점 점수와 고정 검증 임계값 · 세부 유형·강도당 36건", fontsize=10)
    recall = estimates[estimates.metric.eq("Event Recall")]
    for axis, model in zip(axes.flat, models, strict=True):
        for subtype, color in palette.items():
            for variant, style, marker in ((model, "-", "o"), (model + "_untrained", "--", "x")):
                group = recall[recall.model.eq(variant) & recall.subtype.eq(subtype)].sort_values("strength")
                if not group.empty:
                    axis.plot(group.strength, group.estimate, linestyle=style, marker=marker, color=color,
                              linewidth=1.5, markersize=4)
        axis.set_title(model, loc="left", weight="bold", fontsize=11)
        axis.set_xticks(range(1, 7))
        axis.set_yticks([0, .25, .50, .75, 1])
        axis.set_ylim(-.035, 1.035)
        axis.yaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="y", alpha=.23)
    figure.supxlabel(r"강도 $k$ ($\sigma$ 또는 $\sigma_{\mathrm{local}}$의 배수)", x=.54, y=.115)
    figure.supylabel("사건 재현율", x=.025, y=.53)
    handles = [Line2D([0], [0], color=color, marker="o", label=subtype) for subtype, color in palette.items()]
    handles.extend([Line2D([0], [0], color="#333333", label="학습 모델·기준선"),
                    Line2D([0], [0], color="#333333", linestyle="--", marker="x", label="무작위 가중치")])
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(.54, .035), ncol=4, frameon=False)
    figure.savefig(RESULTS / "curves" / "e1_point_recall.png", dpi=160)
    figure.savefig(RESULTS / "curves" / "e1_point_recall.svg", metadata={"Date": None})
    plt.close(figure)


def summarize():
    from src.run import read_config

    manifest = json.loads((EVAL / DATASET / "manifest.json").read_text())
    spec = json.loads(FROZEN.read_text())
    if manifest["frozen_sha256"] != hashlib.sha256(FROZEN.read_bytes()).hexdigest():
        raise ValueError("The frozen experiment parameters changed after generation")
    config = read_config(ROOT / "configs" / "e1_point.yaml")
    verify_data(spec, manifest)
    verify_fits(spec, config)
    estimates, contrasts = size_metrics(manifest, config)
    estimates.to_csv(TABLES / "point_strength.csv", index=False)
    contrasts.to_csv(TABLES / "paired_contrasts.csv", index=False)
    plot_size_curves(estimates, config)

    gates = pd.read_csv(EDA / "gate_by_series.csv")
    source_means = gates.groupby([*SWEEP, "source"])[["pr_auc", "event_recall"]].mean().groupby(SWEEP).mean()
    counts = gates.assign(passing_events=gates.events.where(gates.passed, 0)).groupby(SWEEP).agg(
        events=("events", "sum"), variants=("series_id", "size"), passing_variants=("passed", "sum"),
        passing_events=("passing_events", "sum"))
    counts.join(source_means).reset_index().to_csv(EDA / "gate_by_strength.csv", index=False)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", nargs="?", choices=("generate", "summarize"), default="generate")
    args = parser.parse_args()
    (generate if args.step == "generate" else summarize)()
