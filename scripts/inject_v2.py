"""Build the SECANT v2 development, locked evaluation, and mixed injection sets."""

import argparse
import hashlib
import json
import runpy
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
V1 = runpy.run_path(str(SCRIPTS / "inject.py"))
ORIGINS = runpy.run_path(str(SCRIPTS / "inject_sources.py"))
VERSION = "2.0.0"
DEV = (47131, 47237, 47431)
EVAL = (84131, 84239, 84431)
MIXED = (94217, 94321, 94421)
RESULT = ROOT / "eda" / "synth" / "v2"
SEASONAL_RESULT = RESULT.with_name("seasonal_removal_v3")
SEASONAL_TAPERS = (2, 3, 4)
SEASONAL_KIND = "seasonal_removal"
OUTPUT = ROOT / "data" / "eval"
CONTEXT = ("day_profile_swap", "peak_missing", "offpeak_peak")
COLLECTIVE = ("level_shift", "amplitude_reduction", "variance_increase", "seasonal_removal")
TYPES = {**V1["TYPES"], "offpeak_peak": "Contextual"}
QUOTAS = {"global_spike": 60, "Contextual": 60, **dict.fromkeys(COLLECTIVE, 30)}
COLUMNS = ("timestamp", "value", "label", "anomaly_type", "subtype", "event_id", "split")
EVENT_COLUMNS = ("series_id", "event_id", "start", "stop", "anomaly_type", "subtype", "params", "seed")


@dataclass(frozen=True)
class Candidate:
    start: int
    stop: int
    values: np.ndarray
    params: dict


def scores_v2(values, reference):
    scores = V1["baseline_scores"](values, reference)
    scores["window_dispersion"] = pd.Series(values).diff().rolling(reference.window).std(ddof=0).to_numpy()
    scores["calendar_scaled"] = scores["calendar_median"] / reference.calendar_scale
    return scores


class Reference(V1["NormalReference"]):
    def __init__(self, source):
        super().__init__(source.frame, pd.Timedelta(minutes=source.minutes))
        self.source = source
        self.dev_stop = self.test_start + (len(self.values) - self.test_start) // 4
        self.train = self.values[:self.train_stop]
        self.q_low, self.q_high = self.train_sorted[[0, -1]]
        self.normal_curvature_cap = np.quantile(np.abs(np.diff(self.train, n=2)), 0.97)
        self.window = 2 * self.hour_samples
        slot = self.slot[:self.train_stop]
        week = self.weekday * source.day + self.slot
        weekly = pd.Series(self.train).groupby(week[:self.train_stop]).agg(["size", "median"])
        profile = weekly["median"].where(weekly["size"] >= 3).reindex(week).to_numpy(copy=True)
        missing = np.isnan(profile)
        profile[missing] = self.daily_median[missing]
        self.calendar_median = profile
        self.weekend = self.weekday >= 5
        medians = pd.Series(self.train).groupby([self.weekend[:self.train_stop], slot]).median()
        self.weekend_strength = float(np.mean(np.abs(medians[True] - medians[False])) / self.sigma)
        train_abs_residual = np.abs(self.train - self.calendar_median[:self.train_stop])
        by_clock = pd.Series(train_abs_residual).groupby(slot).quantile(.75)
        self.calendar_scale = np.maximum(by_clock.reindex(self.slot).to_numpy(), .04 * self.sigma)
        self.clean = scores_v2(self.values, self)


def recipes(reference, eda):
    options = {
        "global_spike": [(1, k, 0) for k in (5.0, 8.0, 12.0)],
        "level_shift": [(hours, k, 1) for hours, k in ((4, 1.5), (6, 1.8), (6, 2.6), (8, 2.6))],
        "amplitude_reduction": [(hours, a, 1) for hours, a in ((4, .15), (6, .15), (8, .05), (6, .02))],
        "variance_increase": [(hours, k, taper) for hours, k, taper in
                              ((4, 1.4, 0), (6, 3.0, 0), (4, 1.4, 1), (5, 2.1, 1), (6, 3.0, 1), (8, 3.0, 1))],
    }
    if eda["acf_day"] >= .45 and eda["stl_daily_strength"] >= .50:
        options["seasonal_removal"] = [(hours, k, 1) for hours, k in ((5, 1.0), (7, 1.0), (8, 1.0), (7, 1.5))]
        options["peak_missing"] = [(4, .35, 1), (5, .45, 1), (6, .60, 2), (8, .65, 2), (10, .65, 2)]
        options["offpeak_peak"] = [(4, .35, 1), (5, .45, 1), (6, .55, 2), (8, .60, 2)]
    if eda["acf_week"] >= .55 and eda["week_cells_ge3"] == 7 * reference.source.day and reference.weekend_strength >= .15:
        options["day_profile_swap"] = [(4, .13, 1), (5, .20, 1), (6, .25, 2), (8, .35, 2)]
    return options


def contextual_candidates(ref, kind, recipe, start_at, end_at):
    hours, contrast, blend_hours = recipe
    per_hour = ref.hour_samples
    length, blend = hours * per_hour, blend_hours * per_hour
    weight = V1["cosine_weights"](length, blend)
    progress = np.linspace(0, 1, length)
    train_starts = np.arange(1, ref.train_stop - length)
    train_starts = train_starts[ref.slot[train_starts] % per_hour == 0]
    relative = np.arange(length)
    calendar = ref.calendar_median
    donor_profiles = calendar[train_starts[:, None] + relative]
    donor_actual = ref.values[train_starts[:, None] + relative]
    out = []
    for start in range(start_at + 1, end_at - length):
        if ref.slot[start] % per_hour:
            continue
        stop = start + length
        original = ref.values[start:stop]
        gap = weight * (calendar[start:stop] - donor_profiles)
        if kind == "day_profile_swap":
            donor_ok = (ref.slot[train_starts] == ref.slot[start]) & (ref.weekend[train_starts] != ref.weekend[start])
            differences = np.mean(np.abs(gap), axis=1)
        else:
            donor_ok = (ref.slot[train_starts] != ref.slot[start])
            differences = np.mean(gap, axis=1) * (1 if kind == "peak_missing" else -1)
        indices = np.flatnonzero(donor_ok & (differences >= contrast * ref.sigma))
        if not len(indices):
            continue
        # Favor donors that need little endpoint adjustment and have a different
        # training profile. This uses the raw curves, without detector scores.
        endpoint = np.mean(np.abs(donor_actual[indices][:, [0, -1]] - original[[0, -1]]), axis=1)
        best = indices[np.argsort(endpoint, kind="stable")[:60]]
        accepted = 0
        for index in best:
            donor = int(train_starts[index])
            transplanted = donor_actual[index]
            offset = original[[0, -1]] - transplanted[[0, -1]]
            transplanted = transplanted + offset[0] * (1 - progress) + offset[1] * progress
            y = original + weight * (transplanted - original)
            if y.min() < ref.q_low or y.max() > ref.q_high:
                continue
            if kind == "peak_missing" and np.mean(original - y) < .20 * ref.sigma:
                continue
            if kind == "offpeak_peak" and np.mean(y - original) < .20 * ref.sigma:
                continue
            if kind == "day_profile_swap" and np.mean(np.abs(y - original)) < .15 * ref.sigma:
                continue
            if not V1["smooth_context_joins"](ref, start, stop, y, blend):
                continue
            out.append(Candidate(start, stop, y, {"donor_start": donor, "hours": hours,
                                                  "blend_hours": blend_hours, "profile_gap_sigma": contrast,
                                                  "endpoint_offsets": offset.tolist()}))
            accepted += 1
            if accepted == 3:
                break
    return out


def seasonal_removal_candidates(ref, taper_hours, start_at, end_at):
    """Remove the train daily component between two near-average clock slots."""
    component = ref.daily_median - ref.train.mean()
    # The first day contains one value per clock slot, regardless of its start time.
    cutoff = np.quantile(np.abs(component[:ref.source.day]), .20)
    length_min = 9 * ref.hour_samples
    length_max = 16 * ref.hour_samples
    weights = {length: V1["cosine_weights"](length, taper_hours * ref.hour_samples)
               for length in range(length_min, length_max + 1)}
    near_mean = np.flatnonzero(np.abs(component[start_at + 1:end_at - 1]) <= cutoff) + start_at + 1
    out = []
    for start in near_mean:
        left, right = np.searchsorted(near_mean, (start + length_min - 1, start + length_max))
        for last in near_mean[left:right]:
            stop = last + 1
            length = stop - start
            daily = component[start:stop]
            if daily.std() < .10 * ref.sigma:
                continue
            original = ref.values[start:stop]
            values = original - weights[length] * daily
            if values.min() < ref.q_low or values.max() > ref.q_high or not np.any(values != original):
                continue
            out.append(Candidate(int(start), int(stop), values, {
                "revision": 3, "strength": 1.0, "length_samples": int(length),
                "taper_hours": taper_hours, "endpoint_component_quantile": .20,
            }))
    return out


def candidates(ref, kind, recipe, start_at, end_at, seed):
    if kind in CONTEXT:
        return contextual_candidates(ref, kind, recipe, start_at, end_at)
    if kind == SEASONAL_KIND and isinstance(recipe, dict):
        return seasonal_removal_candidates(ref, recipe["taper_hours"], start_at, end_at)
    hours, strength, taper = recipe
    length = 1 if kind == "global_spike" else hours * ref.hour_samples
    weight = V1["cosine_weights"](length, ref.hour_samples * taper) if taper else np.ones(length)
    rng = np.random.default_rng(seed)
    out = []
    for start in range(start_at + 1, end_at - length):
        stop = start + length
        x = ref.values[start:stop]
        if kind == "global_spike":
            y = np.maximum(x + strength * ref.sigma, ref.q99 + strength * ref.sigma)
        elif kind == "level_shift":
            if x.std() > .7 * ref.sigma:
                continue
            y = x + strength * weight * ref.sigma
        elif kind == "amplitude_reduction":
            if x.std() < .05 * ref.sigma:
                continue
            y = x - (1 - strength) * weight * (x - np.median(x))
        elif kind == "seasonal_removal":
            # The original tuple recipe still reproduces the frozen v2 and mixed cohorts.
            profile = ref.daily_median[start:stop]
            if np.std(profile) < .10 * ref.sigma:
                continue
            y = x - strength * weight * (profile - ref.median)
        elif kind == "variance_increase":
            if np.ptp(x) > 2.5 * ref.sigma:
                continue
            noise = rng.uniform(-1, 1, length)
            if taper:
                noise = (0.75 + 0.25 * np.abs(noise)) * (-1.0) ** np.arange(length) * weight
            noise -= noise.mean()
            noise /= noise.std()
            residual = x - ref.daily_median[start:stop]
            if np.dot(noise, residual - residual.mean()) < 0:
                noise *= -1
            y = x + strength * ref.resid_sigma * noise
        else:
            raise ValueError(kind)
        if np.min(y) >= 0 and np.any(y != x):
            out.append(Candidate(start, stop, y, {"strength": strength, "length_samples": length,
                                                  "taper_hours": taper}))
    return out


def pick(pool, count, seed, used, gap):
    """Randomize donors and prefer early finishing intervals when space is tight."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pool)).tolist()
    taken = []
    for positions in (order, sorted(order, key=lambda index: pool[index].stop)):
        occupied = used.copy()
        picked = []
        for index in positions:
            item = pool[index]
            if occupied[max(0, item.start - gap):item.stop + gap].any():
                continue
            picked.append(item)
            occupied[item.start:item.stop] = True
            if len(picked) == count:
                break
        if len(picked) > len(taken):
            taken = picked
        if len(taken) == count:
            break
    return taken


def build_case(ref, series_id, selected):
    output = ref.source.frame.copy()
    output = output.assign(label=0, anomaly_type="normal", subtype="normal", event_id=0, split="test")
    output.loc[:ref.train_stop - 1, "split"] = "train"
    output.loc[ref.train_stop:ref.test_start - 1, "split"] = "val"
    rows = []
    for event_id, (kind, item, seed) in enumerate(sorted(selected, key=lambda e: e[1].start), 1):
        start, stop = item.start, item.stop
        output.loc[start:stop - 1, "value"] = item.values
        output.loc[start:stop - 1, ["label", "anomaly_type", "subtype", "event_id"]] = (1, TYPES[kind], kind, event_id)
        rows.append(dict(series_id=series_id, event_id=event_id, start=start, stop=stop,
                         anomaly_type=TYPES[kind], subtype=kind,
                         params=json.dumps(item.params, sort_keys=True), seed=seed))
    return output[list(COLUMNS)], rows


def measure(ref, case, events, stage):
    start, stop = ((ref.test_start, ref.dev_stop) if stage == "dev" else (ref.dev_stop, len(ref.values)))
    return {row["detector"]: row for row in V1["score_case"](
        case, ref, ref.clean, events, start, stop, score_fn=scores_v2)}


GROUP_DETECTOR = {"level_shift": "window_level", "amplitude_reduction": "window_flatness",
                  "variance_increase": "window_dispersion", "seasonal_removal": "window_curvature"}


def gate(kind, scores):
    local = [scores[detector] for detector in ("difference", "moving_average")]
    local_ap = max(row["pr_auc"] for row in local)
    local_er = max(row["event_recall"] for row in local)
    if kind == "global_spike":
        result = scores["moving_average"]
        passed = result["pr_auc"] >= .50 and result["event_recall"] >= .80
        return passed, min(result["pr_auc"], result["event_recall"])
    if kind in CONTEXT:
        row = scores["calendar_scaled" if kind == "offpeak_peak" else "calendar_median"]
        weekly = kind != "day_profile_swap" or row["pr_auc"] >= scores["daily_median"]["pr_auc"] + .03
        local_excess = max(item["event_recall"] - item["clean_event_recall"] for item in local)
        passed = (row["pr_auc"] >= local_ap + .01 and row["event_recall"] >= 2 / 3
                  and row["event_recall"] >= local_er + .08 and local_excess <= 1 / 3
                  and row["event_recall"] >= row["clean_event_recall"] + .20 and weekly)
        return passed, row["pr_auc"] - local_ap + row["event_recall"] - max(0.0, local_excess)
    row, diff = scores[GROUP_DETECTOR[kind]], scores["difference"]
    passed = ((row["pr_auc"] >= diff["pr_auc"] + .01 and row["event_recall"] + .10 >= diff["event_recall"])
              or (row["pr_auc"] + .01 >= diff["pr_auc"] and row["event_recall"] >= diff["event_recall"]))
    return passed, row["pr_auc"] - diff["pr_auc"] + row["event_recall"] - diff["event_recall"]


def average_trials(trials):
    return {detector: dict(detector=detector, **{
        metric: float(np.mean([trial[detector][metric] for trial in trials]))
        for metric in trials[0][detector] if metric != "detector"
    }) for detector in trials[0]}


def write_measurement(rows, ref, kind, recipe, scores, passed, stage, events):
    rows.extend(dict(source=ref.source.name, subtype=kind, stage=stage, recipe=json.dumps(recipe),
                     primary=ref.source.primary, passed=passed, events=events, **row) for row in scores.values())


def development(refs, eda):
    score_rows, trial_rows, locked, dev_cases = [], [], {}, []
    for index, ref in enumerate(refs):
        name = ref.source.name
        locked[name] = {}
        for kind, options in recipes(ref, eda[name]).items():
            best = None
            for recipe in options:
                trials, variants = [], []
                fixed = None
                for seed in DEV:
                    if fixed is None or kind == "variance_increase":
                        fixed = candidates(ref, kind, recipe, ref.test_start, ref.dev_stop, [seed, index])
                    pool = fixed
                    samples = pick(pool, 5, [seed, index], np.zeros(len(ref.values), dtype=bool), ref.window)
                    if len(samples) < 2:
                        continue
                    series_id = f"{name}__{kind}__s{seed}"
                    table, events = build_case(ref, series_id, [(kind, item, seed) for item in samples])
                    trials.append(measure(ref, table, events, "dev"))
                    variants.append((seed, table, events))
                if len(trials) < len(DEV):
                    trial_rows.append(dict(source=name, subtype=kind, recipe=json.dumps(recipe),
                                           passed=False, runs=len(trials), reason="fewer than two events in a dev seed"))
                    continue
                aggregate = average_trials(trials)
                passed, rank = gate(kind, aggregate)
                row = dict(source=name, subtype=kind, recipe=json.dumps(recipe), passed=passed, runs=len(trials),
                           rank=rank, reason="gate" if not passed else "candidate")
                trial_rows.append(row)
                write_measurement(score_rows, ref, kind, recipe, aggregate, passed, "dev_trials", sum(len(v[2]) for v in variants))
                if best is None or (passed, rank) > (best[0], best[1]):
                    best = (passed, rank, recipe, aggregate, variants)
            if best is None:
                continue
            passed, _, recipe, aggregate, variants = best
            write_measurement(score_rows, ref, kind, recipe, aggregate, passed, "dev_selected", sum(len(v[2]) for v in variants))
            dev_cases.extend((ref, table, events, seed) for seed, table, events in variants)
            if passed and ref.source.primary:
                locked[name][kind] = recipe
            print(f"DEV {name}/{kind}: {'PASS' if passed else 'FAIL'} {recipe}")
    pd.DataFrame(trial_rows).to_csv(RESULT / "dev_trials.csv", index=False)
    pd.DataFrame(score_rows).to_csv(RESULT / "dev_scores.csv", index=False)
    write_dataset("synth_dev", dev_cases, DEV)
    return locked


def budget(kind):
    return 28 if kind in CONTEXT else 18 if kind == "global_spike" else 14


def allocate_context(ref, pools):
    gap = ref.hour_samples
    used = np.zeros(len(ref.values), dtype=bool)
    chosen = {kind: [] for kind in pools}
    pending = []
    for kind, (pool, seed) in pools.items():
        for item in pick(pool, 2, seed, used, gap):
            chosen[kind].append(item)
            used[item.start:item.stop] = True
        shuffled = np.random.default_rng(seed).permutation(len(pool))
        pending.extend((kind, pool[index]) for index in shuffled)
    for kind, item in sorted(pending, key=lambda pair: pair[1].stop):
        if len(chosen[kind]) >= budget(kind) or used[item.start - gap:item.stop + gap].any():
            continue
        chosen[kind].append(item)
        used[item.start:item.stop] = True
    return chosen


def evaluations(refs, locked):
    score_rows, eval_cases, mixed_cases = [], [], []
    for index, ref in enumerate(refs):
        name = ref.source.name
        options = locked[name]
        pools = {}
        for subindex, (kind, recipe) in enumerate(options.items()):
            seed = EVAL[(index + subindex) % len(EVAL)]
            pool = candidates(ref, kind, recipe, ref.dev_stop, len(ref.values), [seed, index, subindex])
            pools[kind] = (pool, seed)
        contextual = allocate_context(ref, {kind: pair for kind, pair in pools.items() if kind in CONTEXT})
        for kind, (pool, seed) in pools.items():
            selected = contextual[kind] if kind in CONTEXT else pick(
                pool, budget(kind), seed, np.zeros(len(ref.values), dtype=bool), ref.window)
            if not selected:
                print(f"EVAL {name}/{kind}: no feasible events")
                continue
            table, events = build_case(ref, f"{name}__{kind}", [(kind, item, seed) for item in selected])
            scores = measure(ref, table, events, "eval")
            passed, _ = gate(kind, scores)
            write_measurement(score_rows, ref, kind, recipe, scores, passed, "eval", len(events))
            eval_cases.append((ref, table, events, seed))
            print(f"EVAL {name}/{kind}: {len(events)} events; gate {'PASS' if passed else 'FAIL'}")
        if set(TYPES[kind] for kind in options) != {"Point", "Collective", "Contextual"}:
            continue
        occupied = np.zeros(len(ref.values), dtype=bool)
        mixed = []
        for subindex, kind in enumerate(sorted(options, key=lambda kind: kind not in CONTEXT)):
            seed = MIXED[(index + subindex) % len(MIXED)]
            pool = candidates(ref, kind, options[kind], ref.dev_stop, len(ref.values), [seed, index, subindex])
            for item in pick(pool, 2, [seed, index, subindex], occupied, ref.window):
                mixed.append((kind, item, seed))
                occupied[item.start:item.stop] = True
        if set(TYPES[kind] for kind, _, _ in mixed) == {"Point", "Collective", "Contextual"}:
            table, events = build_case(ref, f"{name}__mixed", mixed)
            mixed_cases.append((ref, table, events, None))
    return eval_cases, mixed_cases, pd.DataFrame(score_rows)


def fingerprint(*paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def dataset_entry(ref, events, seed):
    source = ref.source
    return dict(series_id=events[0]["series_id"], source=source.name, origin=source.origin,
                primary=source.primary, fit_group=source.name, interval_minutes=source.minutes,
                period_daily=source.day, period_weekly=7 * source.day,
                train_start=0, train_stop=ref.train_stop, val_start=ref.train_stop,
                val_stop=ref.test_start, test_start=ref.test_start, test_stop=len(ref.values),
                development_stop=ref.dev_stop, seed=seed, train_anomaly_points=0, val_anomaly_points=0)


def write_dataset(name, cases, cohort, *, root=OUTPUT, validity=None):
    folder = root / name
    series = folder / "series"
    series.mkdir(parents=True, exist_ok=True)
    entries, event_rows = [], []
    for ref, table, events, seed in cases:
        entry = dataset_entry(ref, events, seed)
        if validity is not None:
            entry["type_gate_passed"] = validity[entry["series_id"]]
        table.to_csv(series / f"{entry['series_id']}.csv", index=False)
        entries.append(entry)
        event_rows.extend(events)
    if name == "synth_dev":
        retained = {entry["series_id"] for entry in entries}
        for path in series.glob("*.csv"):
            if path.stem not in retained:
                path.unlink()
    pd.DataFrame(event_rows, columns=EVENT_COLUMNS).to_csv(folder / "events.csv", index=False)
    (folder / "manifest.json").write_text(json.dumps(dict(dataset=name, generator="scripts/inject.py --v2",
                                                         version=VERSION, seeds=cohort, series=entries), indent=2) + "\n")
    return folder


def validate_dataset(folder, refs):
    manifest = json.loads((folder / "manifest.json").read_text())
    events = pd.read_csv(folder / "events.csv")
    assert tuple(events.columns) == EVENT_COLUMNS
    assert set(events.series_id) == {entry["series_id"] for entry in manifest["series"]}
    assert {p.stem for p in (folder / "series").glob("*.csv")} == set(events.series_id)
    allowed = set(manifest["seeds"])
    assert set(events.seed) <= allowed
    for entry in manifest["series"]:
        series_id = entry["series_id"]
        source = refs[entry["source"]]
        table = pd.read_csv(folder / "series" / f"{series_id}.csv", parse_dates=["timestamp"])
        assert tuple(table.columns) == COLUMNS and len(table) == entry["test_stop"]
        assert table.timestamp.equals(source.source.frame.timestamp)
        assert table.label.isin((0, 1)).all() and np.isfinite(table.value).all() and (table.value >= 0).all()
        assert table.anomaly_type.isin({"normal", "Point", "Collective", "Contextual"}).all()
        labels = table.label.to_numpy()
        expected_split = np.repeat(("train", "val", "test"), np.diff([0, source.train_stop, source.test_start, len(labels)]))
        np.testing.assert_array_equal(table.split, expected_split)
        assert np.all(labels[table.split.ne("test")] == 0)
        np.testing.assert_array_equal(table.event_id.ne(0), labels.astype(bool))
        np.testing.assert_array_equal(table.anomaly_type.ne("normal"), labels.astype(bool))
        np.testing.assert_array_equal(table.subtype.ne("normal"), labels.astype(bool))
        np.testing.assert_allclose(table.value[labels == 0], source.values[labels == 0], rtol=1e-13, atol=1e-13)
        assigned = np.zeros(len(labels), dtype=bool)
        for row in events[events.series_id.eq(series_id)].itertuples(index=False):
            start, stop = row.start, row.stop
            assert source.test_start <= start < stop <= len(labels) and not assigned[start:stop].any()
            assert (stop <= source.dev_stop) if folder.name == "synth_dev" else (start >= source.dev_stop)
            block = table.iloc[start:stop]
            assert block.label.eq(1).all() and block.event_id.eq(row.event_id).all()
            assert block.anomaly_type.eq(row.anomaly_type).all() and block.subtype.eq(row.subtype).all()
            params = json.loads(row.params)
            if row.anomaly_type == "Point":
                assert stop - start == 1 and block.value.iloc[0] > source.q99
            if row.anomaly_type == "Contextual":
                assert params["donor_start"] + stop - start <= source.train_stop
                assert block.value.between(source.q_low - 1e-12, source.q_high + 1e-12).all()
                np.testing.assert_allclose(block.value.iloc[[0, -1]], source.values[[start, stop - 1]], rtol=1e-13)
            assert row.anomaly_type == TYPES[row.subtype]
            assigned[start:stop] = True
        np.testing.assert_array_equal(assigned, labels.astype(bool))
    print(f"PASS contract {folder.name}: {len(manifest['series'])} series, {len(events)} events; schema, bounds, labels, untouched train/val and clean values")
    return manifest, events


def replace_seasonal_cases(name, cases, indexed, validity=None):
    """Validate the complete cohort before replacing only its seasonal files and rows."""
    folder = OUTPUT / name
    manifest_path = folder / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    old_ids = {entry["series_id"] for entry in manifest["series"]
               if entry["series_id"].split("__")[1] == SEASONAL_KIND}
    entries, event_lines = {}, {}
    with tempfile.TemporaryDirectory(prefix="seasonal_pending_", dir=OUTPUT) as temp:
        staged = Path(temp) / name
        series = staged / "series"
        series.mkdir(parents=True)
        for ref, table, events, seed in cases:
            entry = dataset_entry(ref, events, seed)
            series_id = entry["series_id"]
            entry["injection_revision"] = 3
            if validity is not None:
                entry["type_gate_passed"] = bool(validity[series_id])
            entries[series_id] = entry
            table.to_csv(series / f"{series_id}.csv", index=False)
            event_lines[series_id] = pd.DataFrame(events, columns=EVENT_COLUMNS).to_csv(index=False, header=False)
        for path in (folder / "series").glob("*.csv"):
            if path.stem not in old_ids:
                (series / path.name).symlink_to(path)

        manifest["series"] = [entries.get(entry["series_id"], entry) for entry in manifest["series"]
                              if entry["series_id"] not in old_ids or entry["series_id"] in entries]
        manifest["series"].extend(entry for series_id, entry in entries.items() if series_id not in old_ids)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        with (staged / "events.csv").open("wb") as output:
            for line in (folder / "events.csv").read_bytes().splitlines(keepends=True):
                series_id = line.split(b",", 1)[0].decode()
                if series_id in old_ids:
                    output.write(event_lines.pop(series_id, "").encode())
                else:
                    output.write(line)
            for lines in event_lines.values():
                output.write(lines.encode())

        validate_dataset(staged, indexed)
        for series_id in entries:
            filename = f"{series_id}.csv"
            (series / filename).replace(folder / "series" / filename)
        for filename in ("events.csv", "manifest.json"):
            (staged / filename).replace(folder / filename)
        for series_id in old_ids - entries.keys():
            (folder / "series" / f"{series_id}.csv").unlink()


def seasonal_evaluation_seeds(historical_lock):
    return {source: EVAL[(index + list(options).index(SEASONAL_KIND)) % len(EVAL)]
            for index, (source, options) in enumerate(historical_lock["recipes"].items())
            if SEASONAL_KIND in options}


def seasonal_development(indexed, eval_seeds, digest, source_digests):
    eda = pd.read_csv(ROOT / "eda" / "sources" / "series.csv").set_index("source").to_dict("index")
    cases, trial_rows, score_rows, ranks = {taper: [] for taper in SEASONAL_TAPERS}, [], [], {}
    for taper in SEASONAL_TAPERS:
        recipe = {"taper_hours": taper}
        ranks[taper] = []
        for index, (source, ref) in enumerate(indexed.items()):
            if SEASONAL_KIND not in recipes(ref, eda[source]):
                continue
            pool = candidates(ref, SEASONAL_KIND, recipe, ref.test_start, ref.dev_stop, DEV[0])
            trials, event_counts = [], []
            for seed in DEV:
                selected = pick(pool, 5, [seed, index], np.zeros(len(ref.values), dtype=bool), ref.window)
                event_counts.append(len(selected))
                if not selected:
                    continue
                table, events = build_case(ref, f"{source}__{SEASONAL_KIND}__s{seed}",
                                           [(SEASONAL_KIND, item, seed) for item in selected])
                scores = measure(ref, table, events, "dev")
                write_measurement(score_rows, ref, SEASONAL_KIND, recipe, scores, None, f"dev_seed_{seed}", len(events))
                if len(selected) < 2:
                    continue
                trials.append(scores)
                cases[taper].append((ref, table, events, seed))
            passed, rank = False, None
            if len(trials) == len(DEV):
                scores = average_trials(trials)
                passed, rank = gate(SEASONAL_KIND, scores)
                write_measurement(score_rows, ref, SEASONAL_KIND, recipe, scores, passed, "dev_trials", sum(event_counts))
            trial_rows.append(dict(source=source, taper_hours=taper, candidates=len(pool),
                                   events_by_seed=json.dumps(dict(zip(DEV, event_counts))), passed=passed, rank=rank))
            if source in eval_seeds:
                ranks[taper].append((passed, rank))

    # Use the same three sources as v2 evaluation. Prefer more passing sources,
    # then more measurable sources, then the original gate's rank summed across them.
    chosen = max(SEASONAL_TAPERS, key=lambda taper: (sum(passed for passed, _ in ranks[taper]),
                 sum(rank is not None for _, rank in ranks[taper]),
                 sum(rank for _, rank in ranks[taper] if rank is not None)))
    replace_seasonal_cases("synth_dev", cases[chosen], indexed)
    pd.DataFrame(trial_rows).to_csv(SEASONAL_RESULT / "dev_trials.csv", index=False)
    pd.DataFrame(score_rows).to_csv(SEASONAL_RESULT / "dev_scores.csv", index=False)
    lock = {"sha256": digest, "sources": source_digests, "dev_seeds": DEV,
            "evaluation_seeds": eval_seeds, "recipe": {"taper_hours": chosen}}
    (SEASONAL_RESULT / "frozen.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(f"PASS seasonal development: locked {chosen}h blends for {', '.join(eval_seeds)}")


def seasonal_evaluation(indexed, digest, source_digests):
    lock = json.loads((SEASONAL_RESULT / "frozen.json").read_text())
    if lock["sha256"] != digest or lock["sources"] != source_digests:
        raise ValueError("Generator or source differs from the frozen seasonal development lock")
    recipe = lock["recipe"]
    cases, score_rows, validity = [], [], {}
    for source, seed in lock["evaluation_seeds"].items():
        ref = indexed[source]
        pool = candidates(ref, SEASONAL_KIND, recipe, ref.dev_stop, len(ref.values), seed)
        selected = pick(pool, budget(SEASONAL_KIND), seed, np.zeros(len(ref.values), dtype=bool), ref.window)
        if not selected:
            print(f"EVAL {source}/{SEASONAL_KIND}: no feasible events")
            continue
        series_id = f"{source}__{SEASONAL_KIND}"
        table, events = build_case(ref, series_id, [(SEASONAL_KIND, item, seed) for item in selected])
        scores = measure(ref, table, events, "eval")
        passed, _ = gate(SEASONAL_KIND, scores)
        write_measurement(score_rows, ref, SEASONAL_KIND, recipe, scores, passed, "eval", len(events))
        cases.append((ref, table, events, seed))
        validity[series_id] = passed
        print(f"EVAL {source}/{SEASONAL_KIND}: {len(events)} events; gate {'PASS' if passed else 'FAIL'}")
    replace_seasonal_cases("synth_eval", cases, indexed, validity=validity)
    pd.DataFrame(score_rows).to_csv(SEASONAL_RESULT / "eval_scores.csv", index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "eval", "validate", "seasonal-dev", "seasonal-eval"), required=True)
    args = parser.parse_args(argv)
    RESULT.mkdir(parents=True, exist_ok=True)
    assert not (set(DEV) & set(EVAL) or set(DEV) & set(MIXED) or set(EVAL) & set(MIXED))
    refs = [Reference(ORIGINS["read_source"](name)) for name in ORIGINS["SOURCES"]]
    indexed = {ref.source.name: ref for ref in refs}
    lock = RESULT / "frozen.json"
    digest = fingerprint(*(SCRIPTS / name for name in ("inject.py", "inject_sources.py", "inject_v2.py")))
    source_digests = {name: hashlib.sha256(ref.source.frame.to_csv(index=False).encode()).hexdigest()
                      for name, ref in indexed.items()}
    if args.stage in ("seasonal-dev", "seasonal-eval"):
        SEASONAL_RESULT.mkdir(parents=True, exist_ok=True)
        if (SEASONAL_RESULT / "eval_scores.csv").exists():
            raise FileExistsError("The frozen seasonal evaluation has already been scored")
        if args.stage == "seasonal-dev":
            seasonal_development(indexed, seasonal_evaluation_seeds(json.loads(lock.read_text())), digest, source_digests)
        else:
            seasonal_evaluation(indexed, digest, source_digests)
    elif args.stage == "dev":
        if (OUTPUT / "synth_eval").exists():
            raise FileExistsError("Evaluation already exists. Keep its frozen parameters intact.")
        eda = ORIGINS["write_eda"]([ref.source for ref in refs]).set_index("source").to_dict("index")
        locked = development(refs, eda)
        validate_dataset(OUTPUT / "synth_dev", indexed)
        lock.write_text(json.dumps(dict(version=VERSION, sha256=digest, sources=source_digests, dev_seeds=DEV,
                                        eval_seeds=EVAL, mixed_seeds=MIXED, recipes=locked), indent=2) + "\n")
        print("PASS development: seed sets are disjoint; evaluation recipe frozen")
    elif args.stage == "eval":
        frozen = json.loads(lock.read_text())
        if frozen["sha256"] != digest or frozen["sources"] != source_digests:
            raise ValueError("Generator or source differs from the frozen development lock")
        if any((OUTPUT / f"synth_{stage}").exists() for stage in ("eval", "mixed")):
            raise FileExistsError("Locked evaluation outputs already exist")
        evaluate, mixed, scores = evaluations(refs, frozen["recipes"])
        validity = {f"{row.source}__{row.subtype}": bool(row.passed) for row in scores.itertuples()}
        with tempfile.TemporaryDirectory(prefix="synth_pending_", dir=OUTPUT) as temp:
            root = Path(temp)
            eval_folder = write_dataset("synth_eval", evaluate, EVAL, root=root, validity=validity)
            mixed_folder = write_dataset("synth_mixed", mixed, MIXED, root=root)
            manifest, events = validate_dataset(eval_folder, indexed)
            validate_dataset(mixed_folder, indexed)
            eval_folder.rename(OUTPUT / "synth_eval")
            mixed_folder.rename(OUTPUT / "synth_mixed")
        scores.to_csv(RESULT / "eval_scores.csv", index=False)
        counts = events.subtype.where(events.anomaly_type.ne("Contextual"), "Contextual").value_counts()
        minimums = {key: int(counts.get(key, 0)) for key in QUOTAS}
        cases = pd.DataFrame(manifest["series"])
        train_unique = cases.drop_duplicates("fit_group").train_stop.sum() if len(cases) else 0
        print(f"EVAL QUOTAS {minimums}; target met={all(minimums[k] >= n for k, n in QUOTAS.items())}")
        print(f"EVAL COST cases={len(cases)}, fit_groups={cases.fit_group.nunique() if len(cases) else 0}, "
              f"train_rows_unique={train_unique}")
        print("PASS frozen generation and data contracts; type gate outcomes are reported separately")
    else:
        for stage in ("dev", "eval", "mixed"):
            validate_dataset(OUTPUT / f"synth_{stage}", indexed)


if __name__ == "__main__":
    main()
