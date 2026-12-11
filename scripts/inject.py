"""Inject labeled anomaly mechanisms into chronological NAB normal blocks."""

import argparse
import json
import runpy
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, HourLocator
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synth"
EDA = ROOT / "eda" / "synth"
SOURCES = {
    "nyc_taxi": "realKnownCause/nyc_taxi.csv",
    "art_daily_small_noise": "artificialNoAnomaly/art_daily_small_noise.csv",
}
CONTEXTUAL_BY_SOURCE = {
    "nyc_taxi": "day_profile_swap",
    "art_daily_small_noise": "peak_missing",
}
TYPES = {
    "global_spike": "Point",
    "level_shift": "Collective",
    "amplitude_reduction": "Collective",
    "seasonal_removal": "Collective",
    "variance_increase": "Collective",
    "day_profile_swap": "Contextual",
    "peak_missing": "Contextual",
}


@dataclass(frozen=True)
class Difficulty:
    point_sigma: float
    level_sigma: float
    amplitude_ratio: float
    noise_sigma: float
    collective_hours: int


DIFFICULTIES = {
    "subtle": Difficulty(2.5, 1.10, 0.55, 0.90, 4),
    "medium": Difficulty(4.0, 1.60, 0.30, 1.40, 6),
    "strong": Difficulty(6.0, 2.10, 0.12, 2.10, 8),
}


@dataclass(frozen=True)
class ContextDesign:
    target_hour: int
    donor_hour: int
    hours: int
    blend_hours: int


CONTEXT_DESIGNS = {
    "day_profile_swap": ContextDesign(0, 0, 12, 2),
    "peak_missing": ContextDesign(8, 19, 12, 1),
}

CONTEXT_TRIALS = {
    "day_profile_swap": ((3, 3, 12, 1), (3, 3, 12, 2), (5, 5, 12, 1), (5, 5, 12, 2),
                         (0, 0, 12, 1), (0, 0, 12, 2), (5, 5, 10, 2), (4, 4, 12, 2), (4, 4, 24, 2)),
    "peak_missing": ((7, 19, 12, 1), (7, 19, 13, 1), (7, 19, 13, 2), (7, 19, 12, 2),
                     (8, 19, 12, 1), (8, 19, 12, 2), (7, 20, 12, 2)),
}


def read_normal_block(source):
    """Use the longest regular block outside NAB's documented anomaly windows."""
    directory = DATA / "source"
    original = pd.read_csv(directory / f"{source}.csv", parse_dates=["timestamp"])
    if not original.timestamp.is_monotonic_increasing or original.timestamp.duplicated().any():
        raise ValueError(f"{source} needs unique chronological timestamps")
    if not np.isfinite(original.value).all():
        raise ValueError(f"{source} has a missing or nonfinite observation")
    with (directory / "combined_windows.json").open() as handle:
        windows = json.load(handle)[SOURCES[source]]
    normal = np.ones(len(original), dtype=bool)
    for start, end in windows:
        normal &= ~original.timestamp.between(pd.Timestamp(start), pd.Timestamp(end)).to_numpy()
    step = original.timestamp.diff().dropna().mode().iloc[0]
    gaps = original.timestamp.diff().iloc[1:].ne(step).to_numpy()
    edges = np.flatnonzero(np.r_[True, gaps | ~normal[:-1] | ~normal[1:], True])
    usable = [(a, b) for a, b in zip(edges[:-1], edges[1:]) if normal[a]]
    start, stop = max(usable, key=lambda interval: interval[1] - interval[0])
    return original.iloc[start:stop].reset_index(drop=True), int(start), int(stop), step


class NormalReference:
    """Training-only location, spread and hourly seasonal profile."""

    def __init__(self, baseline, step):
        hour = pd.Timedelta(hours=1)
        if hour % step:
            raise ValueError("A whole number of observations per hour is required")
        self.hour_samples = int(hour / step)
        self.values = baseline.value.to_numpy(dtype=float)
        self.phase = baseline.timestamp.dt.hour.to_numpy()
        self.train_stop = len(baseline) * 60 // 100
        self.test_start = len(baseline) * 75 // 100
        train = self.values[:self.train_stop]
        if len(train) < 3 * 24 * self.hour_samples or train.std() == 0:
            raise ValueError("Need at least three training days with nonconstant values")
        self.train_sorted = np.sort(train)
        self.median = np.median(train)
        self.sigma = train.std()
        self.q97 = np.quantile(train, 0.97)
        self.q99 = np.quantile(train, 0.99)
        by_hour = [train[self.phase[:self.train_stop] == h] for h in range(24)]
        self.hour_medians = np.array([np.median(values) for values in by_hour])
        self.resid_sigma = (train - self.hour_medians[self.phase[:self.train_stop]]).std()
        self.normal_step_cap = np.quantile(np.abs(np.diff(train)), 0.995)
        self.normal_curvature_cap = np.quantile(np.abs(np.diff(train, n=2)), 0.90)
        day_samples = 24 * self.hour_samples
        slot = (baseline.timestamp.dt.hour * self.hour_samples
                + baseline.timestamp.dt.minute * self.hour_samples // 60).to_numpy()
        weekday = baseline.timestamp.dt.day_of_week.to_numpy()
        self.slot = slot
        self.weekday = weekday
        week_slot = weekday * day_samples + slot
        by_slot = pd.Series(train).groupby(slot[:self.train_stop]).median()
        self.daily_median = by_slot.reindex(slot).to_numpy()
        by_week_slot = pd.Series(train).groupby(week_slot[:self.train_stop]).agg(["size", "median"])
        weekly_medians = by_week_slot["median"].where(by_week_slot["size"] >= 5)
        self.calendar_median = weekly_medians.reindex(week_slot).to_numpy(copy=True)
        sparse = np.isnan(self.calendar_median)
        self.calendar_median[sparse] = self.daily_median[sparse]
        self.week_slot_counts = by_week_slot["size"].to_numpy()


def baseline_scores(values, reference):
    """Causal controls that share the same sample grid and frozen calendar fit."""
    window = 2 * reference.hour_samples
    series = pd.Series(values)
    differences = series.diff()
    diff = differences.abs()
    rolling_mean = series.rolling(window).mean()
    roughness = diff.rolling(window).median()
    return {
        "difference": diff.to_numpy(),
        "moving_average": (series - rolling_mean.shift(1)).abs().to_numpy(),
        "calendar_median": (series - reference.calendar_median).abs().to_numpy(),
        "daily_median": (series - reference.daily_median).abs().to_numpy(),
        "window_level": (rolling_mean - reference.median).abs().to_numpy(),
        "window_roughness": roughness.to_numpy(),
        "window_flatness": -roughness.to_numpy(),
        "window_curvature": differences.diff().abs().rolling(window).median().to_numpy(),
    }


def score_case(output, reference, clean_scores, events, start, stop, *, score_fn=baseline_scores):
    """Use the same validation-only thresholds for injected and original test values."""
    rows = []
    labels = output.label.to_numpy()[start:stop]
    for detector, scores in score_fn(output.value.to_numpy(), reference).items():
        original = clean_scores[detector]
        threshold = np.quantile(original[reference.train_stop:reference.test_start], 0.99)
        alerts = scores >= threshold
        placebo_alerts = original >= threshold
        rows.append({
            "detector": detector, "threshold": threshold,
            "pr_auc": average_precision_score(labels, scores[start:stop]),
            "event_recall": np.mean([alerts[e["start"]:e["stop"]].any() for e in events]),
            "clean_pr_auc": average_precision_score(labels, original[start:stop]),
            "clean_event_recall": np.mean([placebo_alerts[e["start"]:e["stop"]].any() for e in events]),
            "positive_fraction": labels.mean(),
        })
    return rows


def ecdf(sorted_sample, values):
    """Empirical cumulative fraction of normal values at or below each value."""
    return np.searchsorted(sorted_sample, values, side="right") / len(sorted_sample)


def cosine_weights(length, blend):
    ramp = (1 - np.cos(np.linspace(0, np.pi, blend + 1))) / 2
    return np.minimum(np.r_[ramp, np.ones(length - blend - 1)],
                      np.r_[np.ones(length - blend - 1), ramp[::-1]])


def smooth_context_joins(reference, start, stop, injected, blend):
    """Include the neighbors when checking slopes and slope changes at the blends."""
    original = reference.values[start - 1:stop + 1]
    replaced = np.r_[original[0], injected, original[-1]]
    for order, cap in ((1, reference.normal_step_cap), (2, reference.normal_curvature_cap)):
        before = np.abs(np.diff(original, n=order))
        after = np.abs(np.diff(replaced, n=order))
        edges = np.r_[:blend + 1, len(after) - blend - 1:len(after)]
        if np.any(after[edges] > np.maximum(cap, before[edges])):
            return False
    return True


def contextual_candidates(reference, subtype, design, start_at, end_at):
    per_hour = reference.hour_samples
    length = design.hours * per_hour
    blend = design.blend_hours * per_hour
    weights = cosine_weights(length, blend)
    targets = np.flatnonzero(reference.slot == design.target_hour * per_hour)
    donors = np.flatnonzero(reference.slot == design.donor_hour * per_hour)
    donors = donors[donors + length <= reference.train_stop]
    candidates = []
    for start in targets[(targets > start_at) & (targets + length < end_at)]:
        stop = start + length
        original = reference.values[start:stop]
        for donor in donors:
            if subtype == "day_profile_swap" and (reference.weekday[start] >= 5) == (reference.weekday[donor] >= 5):
                continue
            transplanted = reference.values[donor:donor + length]
            calendar_gap = (reference.calendar_median[donor:donor + length]
                            - reference.calendar_median[start:stop])
            if np.mean(np.abs(weights * calendar_gap)) < 0.15 * reference.sigma:
                continue
            injected = original + weights * (transplanted - original)
            if injected.min() < reference.train_sorted[0] or injected.max() > reference.train_sorted[-1]:
                continue
            if not smooth_context_joins(reference, start, stop, injected, blend):
                continue
            candidates.append((start, stop, injected, int(donor)))
    return candidates


def event_candidates(reference, subtype, difficulty, rng, start_at, end_at, context_design=None):
    if TYPES[subtype] == "Contextual":
        design = context_design or CONTEXT_DESIGNS[subtype]
        return contextual_candidates(reference, subtype, design, start_at, end_at)
    length = 1 if subtype == "global_spike" else difficulty.collective_hours * reference.hour_samples
    if subtype == "level_shift":
        weights = cosine_weights(length, 2 * reference.hour_samples)
    elif subtype == "amplitude_reduction":
        weights = cosine_weights(length, reference.hour_samples)

    candidates = []
    for start in range(start_at + 1, end_at - length):
        stop = start + length
        original = reference.values[start:stop]
        phase = reference.phase[start:stop]
        expected = reference.hour_medians[phase]
        if subtype == "global_spike":
            injected = original + difficulty.point_sigma * reference.sigma
            if injected[0] <= reference.q99:
                continue
        elif subtype == "level_shift":
            if original.std() >= 0.5 * reference.sigma:
                continue
            injected = original + weights * difficulty.level_sigma * reference.sigma
            if np.quantile(injected, 0.65) < reference.q97:
                continue
        elif subtype == "amplitude_reduction":
            injected = original - weights * (1 - difficulty.amplitude_ratio) * (original - np.median(original))
        elif subtype == "seasonal_removal":
            seasonal = expected - reference.median
            if seasonal.std() < 0.05 * reference.sigma:
                continue  # A flat profile would make this an ordinary level shift.
            injected = original - seasonal
        elif subtype == "variance_increase":
            if np.ptp(original) > reference.sigma:
                continue
            noise = rng.uniform(-1, 1, length)
            noise -= noise.mean()
            noise /= noise.std()
            residual = original - expected
            if np.dot(noise, residual - residual.mean()) < 0:
                noise *= -1
            injected = original + difficulty.noise_sigma * reference.resid_sigma * noise
        if (injected >= 0).all() and (injected != original).any():
            candidates.append((start, stop, injected, None))
    return candidates


def generate_case(baseline, reference, scenario, difficulty, rng, events_per_case, *,
                  contextual_kind=None, start_at=None, end_at=None, context_design=None):
    start_at = reference.test_start if start_at is None else start_at
    end_at = len(baseline) if end_at is None else end_at
    if scenario == "mixed":
        kinds = [kind for kind, type_name in TYPES.items() if type_name != "Contextual"]
        counts = dict.fromkeys([*kinds, contextual_kind], 1)
    else:
        counts = {scenario: events_per_case}
    candidates = {kind: event_candidates(reference, kind, difficulty, rng, start_at, end_at, context_design)
                  for kind in counts}
    selected = []
    occupied = np.zeros(len(baseline), dtype=bool)
    # Place the most constrained mechanisms first. Leave at least one normal point between events.
    for kind in sorted(counts, key=lambda kind: len(candidates[kind])):
        for index in rng.permutation(len(candidates[kind])):
            start, stop, replacement, donor = candidates[kind][index]
            if occupied[start - 1:stop + 1].any():
                continue
            occupied[start:stop] = True
            selected.append((start, stop, replacement, donor, kind))
            counts[kind] -= 1
            if counts[kind] == 0:
                break
        if counts[kind]:
            raise ValueError(f"{scenario}: could not place {counts[kind]} requested {kind} events; "
                             f"found {len(candidates[kind])} candidate intervals")

    output = baseline.copy()
    output["value"] = reference.values.copy()
    output["split"] = "test"
    output.loc[:reference.train_stop - 1, "split"] = "train"
    output.loc[reference.train_stop:reference.test_start - 1, "split"] = "val"
    output["label"] = 0
    output["anomaly_type"] = "normal"
    output["subtype"] = "normal"
    output["event_id"] = 0
    metadata = []
    for event_id, (start, stop, replacement, donor, kind) in enumerate(sorted(selected), start=1):
        output.loc[start:stop - 1, "value"] = replacement
        output.loc[start:stop - 1, "label"] = 1
        output.loc[start:stop - 1, "anomaly_type"] = TYPES[kind]
        output.loc[start:stop - 1, "subtype"] = kind
        output.loc[start:stop - 1, "event_id"] = event_id
        metadata.append({"event_id": event_id, "start": start, "stop": stop,
                         "length": stop - start, "anomaly_type": TYPES[kind], "subtype": kind,
                         "donor_start": donor})
    return output, metadata


def validate_case(output, baseline, reference, events, difficulty):
    """Check binary and event labels, write boundaries, and contextual quantiles."""
    positive = output.label.eq(1).to_numpy()
    np.testing.assert_array_equal(output.value[~positive], baseline.value[~positive])
    np.testing.assert_array_equal(output.event_id.ne(0), positive)
    np.testing.assert_array_equal(output.anomaly_type.ne("normal"), positive)
    assert output.split[positive].eq("test").all() and len(events) == output.event_id[positive].nunique()
    assert np.sum(np.diff(positive.astype(int), prepend=0) == 1) == len(events)
    for event in events:
        start, stop = event["start"], event["stop"]
        assert output.event_id.iloc[start:stop].eq(event["event_id"]).all()
        before = reference.values[start:stop]
        after = output.value.iloc[start:stop].to_numpy()
        assert (before != after).any()
        if event["subtype"] == "global_spike":
            assert stop - start == 1 and after[0] > reference.q99
            np.testing.assert_allclose(after - before, difficulty.point_sigma * reference.sigma)
        if event["subtype"] == "variance_increase":
            expected = reference.hour_medians[reference.phase[start:stop]]
            assert (after - expected).std() > (before - expected).std()
        if event["anomaly_type"] == "Contextual":
            design = CONTEXT_DESIGNS[event["subtype"]]
            blend = design.blend_hours * reference.hour_samples
            donor = event["donor_start"]
            assert donor + (stop - start) <= reference.train_stop
            if event["subtype"] == "day_profile_swap":
                assert (reference.weekday[donor] >= 5) != (reference.weekday[start] >= 5)
            assert reference.slot[donor] == design.donor_hour * reference.hour_samples
            assert reference.slot[start] == design.target_hour * reference.hour_samples
            event["join_step_added"] = float(np.max(np.abs(after[[0, -1]] - before[[0, -1]])))
            assert event["join_step_added"] == 0
            assert smooth_context_joins(reference, start, stop, after, blend)

    context = output.loc[output.anomaly_type.eq("Contextual"), ["event_id", "subtype", "timestamp", "value"]].copy()
    if not context.empty:
        context["train_percentile"] = ecdf(reference.train_sorted, context.value)
        context["clean_full_percentile"] = ecdf(np.sort(reference.values), context.value)
        expected = reference.calendar_median[context.index]
        context["calendar_residual"] = np.abs(context.value - expected)
        context["clean_calendar_residual"] = np.abs(reference.values[context.index] - expected)
        assert context.value.between(reference.train_sorted[0], reference.train_sorted[-1]).all()
        assert context.value.between(reference.values.min(), reference.values.max()).all()
    return context


def draw_examples(examples, source, seed, directory):
    colors = {"Point": "#994b12", "Collective": "#3c569c", "Contextual": "#007c66"}
    for anomaly_type, color in colors.items():
        rows = [(subtype, example) for subtype, example in examples.items() if TYPES[subtype] == anomaly_type]
        height = 3.75 if anomaly_type == "Contextual" else 2.55 * len(rows)
        fig, axes = plt.subplots(len(rows), 1, figsize=(9.5, height), squeeze=False, layout="constrained")
        fig.suptitle(f"{anomaly_type} anomalies · {source} · medium · seed {seed}", x=0.01, ha="left")
        for ax, (subtype, (output, baseline, reference, event)) in zip(axes[:, 0], rows):
            start, stop = event["start"], event["stop"]
            radius = 4 * reference.hour_samples
            view = slice(max(reference.test_start, start - radius), min(len(output), stop + radius))
            grid = baseline.timestamp if anomaly_type == "Contextual" else np.arange(len(output))
            ax.plot(grid[view], baseline.value.iloc[view], color="#777b83", lw=1.4, label="Clean baseline")
            ax.plot(grid[start:stop], output.value.iloc[start:stop], color=color, lw=2.2, label="Injected value",
                    marker="o" if anomaly_type == "Point" else None, ms=4)
            title = subtype.replace("_", " ").capitalize()
            if anomaly_type == "Contextual":
                blend = CONTEXT_DESIGNS[subtype].blend_hours * reference.hour_samples
                ax.axvspan(grid[start], grid[stop - 1], color=color, alpha=0.10, label="Labeled event")
                ax.axvspan(grid[start], grid[start + blend], color=color, alpha=0.19, label="Cosine blend")
                ax.axvspan(grid[stop - 1 - blend], grid[stop - 1], color=color, alpha=0.19)
                ax.plot(grid[view], reference.calendar_median[view], color="#532878", lw=1.1,
                        ls="--", label="Training calendar median")
                ax.xaxis.set_major_locator(HourLocator(interval=3))
                ax.xaxis.set_major_formatter(DateFormatter("%a %H:%M"))
                donor_day = grid[event["donor_start"]].strftime("%a %H:%M")
                title += f" · donor {donor_day}"
            else:
                ax.axvspan(start - 0.5, stop - 0.5, color=color, alpha=0.14, label="Labeled event")
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set(title=title, ylabel="Observed value")
            ax.grid(axis="y", alpha=0.2)
        if anomaly_type == "Contextual":
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=5, fontsize=8, frameon=False)
        else:
            axes[0, 0].legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
        axes[-1, 0].set_xlabel("Original time" if anomaly_type == "Contextual" else "Sample index in clean source block")
        fig.savefig(directory / f"{source}_{anomaly_type.lower()}.png", dpi=155)
        plt.close(fig)


def calibrate_context(baseline, reference, clean_scores, source, subtype):
    """Compare candidate shapes on validation, with one event per trial."""
    rows = []
    start, stop = reference.train_stop, reference.test_start
    for params in CONTEXT_TRIALS[subtype]:
        design = ContextDesign(*params)
        pairs = contextual_candidates(reference, subtype, design, start, stop)
        placements = len({pair[0] for pair in pairs})
        details = dict(source=source, subtype=subtype, **asdict(design), targets=placements,
                       selected=design == CONTEXT_DESIGNS[subtype])
        if not placements:
            rows.append(details)
            continue
        for trial in range(12):
            output, events = generate_case(
                baseline, reference, subtype, DIFFICULTIES["medium"], np.random.default_rng([9843, trial]),
                1, start_at=start, end_at=stop, context_design=design,
            )
            rows.extend(dict(score, **details, trial=trial)
                        for score in score_case(output, reference, clean_scores, events, start, stop))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261209, help="nonnegative random seed")
    parser.add_argument("--events", type=int, default=3, help="event count per single-mechanism case")
    args = parser.parse_args()
    if args.seed < 0 or args.events < 1:
        parser.error("seed must be nonnegative and events must be positive")
    output_dir = DATA / f"seed_{args.seed}"
    figs = EDA / "figs" if args.seed == 20261209 else EDA / "figs" / f"seed_{args.seed}"
    manifests, event_rows, contextual, score_rows, calibration_rows = [], [], [], [], []
    verified_cases, source_examples = {}, {}
    for source_id, source in enumerate(SOURCES):
        baseline, original_start, original_stop, step = read_normal_block(source)
        reference = NormalReference(baseline, step)
        clean_scores = baseline_scores(reference.values, reference)
        contextual_kind = CONTEXTUAL_BY_SOURCE[source]
        scenarios = [kind for kind, type_name in TYPES.items() if type_name != "Contextual"]
        scenarios.extend((contextual_kind, "mixed"))
        calibration_rows.extend(calibrate_context(baseline, reference, clean_scores, source, contextual_kind))
        examples = {}
        for tier_id, (tier, difficulty) in enumerate(DIFFICULTIES.items()):
            for scenario_id, scenario in enumerate(scenarios):
                seed_words = [args.seed, source_id, tier_id, scenario_id]
                case = f"{source}__{tier}__{scenario}"
                output, events = generate_case(baseline, reference, scenario, difficulty,
                                               np.random.default_rng(seed_words), args.events,
                                               contextual_kind=contextual_kind)
                qcheck = validate_case(output, baseline, reference, events, difficulty)
                if not qcheck.empty:
                    contextual.append(qcheck.assign(case=case, source=source, tier=tier))
                if scenario != "mixed":
                    score_rows.extend(dict(row, case=case, source=source, tier=tier, subtype=scenario,
                                           anomaly_type=TYPES[scenario], event_count=len(events))
                                      for row in score_case(output, reference, clean_scores, events,
                                                            reference.test_start, len(baseline)))
                if tier == "medium" and scenario in TYPES:
                    examples[scenario] = (output, baseline, reference, events[0])
                event_rows.extend(dict(event, case=case) for event in events)
                manifests.append({"case": case, "source": source, "seed": args.seed,
                                  "rng_seed_words": seed_words, "tier": tier, "scenario": scenario,
                                  "original_start": original_start, "original_stop": original_stop,
                                  "train_stop": reference.train_stop, "test_start": reference.test_start,
                                  "step_minutes": step.total_seconds() / 60, **asdict(difficulty),
                                  "context_design": asdict(CONTEXT_DESIGNS[contextual_kind])})
                verified_cases[case] = output
                if tier == "medium" and scenario == "mixed":
                    repeated, repeated_events = generate_case(baseline, reference, scenario, difficulty,
                                                              np.random.default_rng(seed_words), args.events,
                                                              contextual_kind=contextual_kind)
                    validate_case(repeated, baseline, reference, repeated_events, difficulty)
                    pd.testing.assert_frame_equal(output, repeated, check_exact=True)
                    assert events == repeated_events
        source_examples[source] = examples
        print(f"{source}: source rows [{original_start}, {original_stop}); {step}; "
              f"train/val/test={reference.train_stop}/{reference.test_start - reference.train_stop}/"
              f"{len(baseline) - reference.test_start}")
        counts = reference.week_slot_counts
        print(f"{source}: weekly cell counts [{counts.min()}, {counts.max()}]; "
              f"weekly cells used={np.count_nonzero(counts >= 5)}")
    output_dir.mkdir(exist_ok=True, parents=True)
    figs.mkdir(exist_ok=True, parents=True)
    for case, output in verified_cases.items():
        output.to_csv(output_dir / f"{case}.csv", index=False)
    for source, examples in source_examples.items():
        draw_examples(examples, source, args.seed, figs)
    (output_dir / "manifest.json").write_text(json.dumps(manifests, indent=2) + "\n")
    event_table = pd.DataFrame(event_rows).astype({"donor_start": "Int64"})
    event_table.to_csv(output_dir / "events.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(EDA / f"context_calibration_{args.seed}.csv", index=False)
    scores = pd.DataFrame(score_rows)
    scores.to_csv(EDA / f"type_validity_{args.seed}.csv", index=False)
    quantiles = pd.concat(contextual, ignore_index=True)
    evidence_path = EDA / f"contextual_quantiles_{args.seed}.csv"
    quantiles.to_csv(evidence_path, index=False)
    for (source, subtype), rows in quantiles.groupby(["source", "subtype"]):
        print(f"{source}/{subtype}: {len(rows)} values; train percentiles "
              f"[{100 * rows.train_percentile.min():.2f}, {100 * rows.train_percentile.max():.2f}]; "
              f"clean-full percentiles [{100 * rows.clean_full_percentile.min():.2f}, "
              f"{100 * rows.clean_full_percentile.max():.2f}]")
        checks = scores[(scores.source == source) & (scores.subtype == subtype)]
        averages = checks.groupby("detector")[["pr_auc", "event_recall"]].mean()
        for detector in ("difference", "moving_average", "calendar_median"):
            ap, recall = averages.loc[detector]
            print(f"  {detector}: PR-AUC={ap:.3f}, Event Recall={recall:.3f}")
    print(f"seed={args.seed}; cases={len(manifests)}; events={len(event_rows)}")
    print("PASS: test-only placement, normal values unchanged, event labels, spike size, variance increase, "
          "contextual bounds, zero added boundary jumps and capped blend slopes and curvature, exact same-seed regeneration")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--v2"]:
        runpy.run_path(str(Path(__file__).with_name("inject_v2.py")))["main"](sys.argv[2:])
    else:
        main()
