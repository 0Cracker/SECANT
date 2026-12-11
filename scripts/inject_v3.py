"""Build the source-disjoint SECANT v3 development and sealed evaluation sets."""

import argparse
import hashlib
import json
import runpy
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import check_contract, inject_point, select_sources_v3

SCRIPTS = ROOT / "scripts"
V2 = runpy.run_path(str(SCRIPTS / "inject_v2.py"))
V2["TYPES"]["local_spike"] = "Point"
FROZEN = ROOT / "eda/synth/v2/frozen.json"
SEASONAL = ROOT / "eda/synth/seasonal_removal_v3/frozen.json"
LOCK_INPUTS = (FROZEN, SEASONAL, inject_point.FROZEN, select_sources_v3.SPLIT,
               select_sources_v3.CLOUD_EDA, select_sources_v3.NAB_EDA,
               ROOT / "data/nab/labels/combined_windows.json",
               *(SCRIPTS / name for name in ("inject_v3.py", "inject.py", "inject_v2.py",
                                             "inject_point.py", "inject_sources.py", "select_sources_v3.py",
                                             "check_contract.py")))
SEEDS = {"synth_dev2": 26031, "synth_eval2": 36037}
STRENGTHS = {"global_spike": (1, 2, 3, 5), "local_spike": (2, 3, 4, 6)}
GOAL = 30
KEYS = (*(f"{kind}:{k}" for kind, strengths in STRENGTHS.items() for k in strengths),
        *V2["COLLECTIVE"], *V2["CONTEXT"])


class ShortCPUReference(V2["V1"]["NormalReference"]):
    """Apply v2 scoring on short CPU blocks with no populated weekly calendar cells."""

    def __init__(self, source):
        super().__init__(source.frame, pd.Timedelta(minutes=source.minutes))
        self.source = source
        self.dev_stop = self.test_start
        self.q_low, self.q_high = self.train_sorted[[0, -1]]
        self.window = 2 * self.hour_samples
        self.calendar_median = self.daily_median
        residual = np.abs(self.values[:self.train_stop] - self.calendar_median[:self.train_stop])
        by_clock = pd.Series(residual).groupby(self.slot[:self.train_stop]).quantile(.75)
        self.calendar_scale = np.maximum(by_clock.reindex(self.slot).to_numpy(), .04 * self.sigma)
        self.clean = V2["scores_v2"](self.values, self)


@dataclass
class Case:
    ref: object
    entry: dict
    table: pd.DataFrame
    events: list


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(folder):
    return {str(path.relative_to(folder)): digest(path) for path in sorted(folder.rglob("*"))
            if path.is_file() and path.name != "LOCK.json"}


def make_reference(row):
    source = select_sources_v3.read_source(row["source"], row["family"], row["filename"])
    if row["stratum"] == "weak_cpu" and row["week_cells_ge3"] == 0:
        return ShortCPUReference(source)
    return V2["Reference"](source)


def frozen_recipe(source, stratum, kind, recipes):
    if kind == "seasonal_removal":
        return json.loads(SEASONAL.read_text())["recipe"]
    if kind in recipes.get(source, {}):
        return recipes[source][kind]
    primary = select_sources_v3.LEGACY[stratum]
    options = [tuple(recipes[name][kind]) for name in primary if kind in recipes[name]]
    if not options:
        options = [tuple(kinds[kind]) for kinds in recipes.values() if kind in kinds]
    counts = Counter(options)
    # Resolve ties by ascending duration, strength and taper before seeing new gates.
    return min(counts, key=lambda recipe: (-counts[recipe], recipe))


def make_case(ref, kind, strength, replicate, selected, seed, recipe):
    tag = f"__k{strength}__r{replicate}" if strength is not None else ""
    sid = f"{ref.source.name}__{kind}{tag}"
    table, events = V2["build_case"](ref, sid, [(kind, item, seed) for item in selected])
    scores = V2["V1"]["score_case"](table, ref, ref.clean, events, ref.test_start, len(table),
                                   score_fn=V2["scores_v2"])
    passed, _ = V2["gate"]("global_spike" if kind in STRENGTHS else kind,
                           {row["detector"]: row for row in scores})
    entry = V2["dataset_entry"](ref, events, seed)
    entry.pop("development_stop")
    entry.update(injection_subtype=kind, injection_strength=strength, type_gate_passed=bool(passed),
                 recipe=recipe)
    return Case(ref, entry, table, events)


def point_cases(ref, seed, spec, quantity, keys, prior=()):
    values = ref.values
    train = values[:ref.train_stop]
    test = np.arange(ref.test_start, len(values))
    steps = spec["window_hours"] * 60 // ref.source.minutes
    means = inject_point.prior_mean(values, steps)
    residual = (values - means)[steps:ref.train_stop]
    scale = float(spec["mad_scale"] * np.median(np.abs(residual - np.median(residual))))
    sigma = float(train.std(ddof=spec["train_sigma_ddof"]))
    low, high = map(float, np.quantile(train, spec["train_normal_quantiles"]))
    signs = np.random.default_rng(seed).choice([-1, 1], size=len(values))
    for kind, strengths in STRENGTHS.items():
        for strength in strengths:
            key = f"{kind}:{strength}"
            if key not in keys:
                continue
            if kind == "local_spike":
                if scale <= 0:
                    continue
                desired, _, _ = inject_point.local_values(values, means, strength, scale, low, high, signs)
            else:
                desired = np.maximum(values, high) + strength * sigma
            feasible = np.isfinite(desired) & (desired != values)
            previous = [case for case in prior if case_key(case.entry) == key]
            used = {row["start"] for case in previous for row in case.events}
            for replica in range(len(previous) + 1, quantity + 1):
                if len(used) >= quantity:
                    break
                count = min(spec["events_per_source"], quantity - len(used))
                positions = inject_point.allocate(test, feasible, used, count, seed, replica, ref.source.minutes, spec)
                if not positions:
                    break
                used.update(positions)
                selected = []
                for start in positions:
                    params = dict(strength=strength, sigma=sigma, sigma_local=scale, train_q01=low,
                                  train_q99=high, window_steps=steps, length_samples=1,
                                  original_value=float(values[start]), injected_value=float(desired[start]))
                    if kind == "local_spike":
                        params.update(previous_mean=float(means[start]),
                                      direction=1 if desired[start] > means[start] else -1)
                    selected.append(V2["Candidate"](start, start + 1, desired[start:start + 1], params))
                yield make_case(ref, kind, strength, replica, selected, seed, None)


def case_key(entry):
    kind = entry["injection_subtype"]
    strength = entry["injection_strength"]
    return kind if strength is None else f"{kind}:{strength}"


def count_events(cases):
    result = {key: {"events": 0, "passed": 0, "passed_sources": set()} for key in KEYS}
    for case in cases:
        row = result[case_key(case.entry)]
        events = len(case.events)
        row["events"] += events
        if case.entry["type_gate_passed"]:
            row["passed"] += events
            row["passed_sources"].add(case.entry["source"])
    return {key: {**row, "passed_sources": sorted(row["passed_sources"])} for key, row in result.items()}


def interval_pool(ref, stratum, seed, recipes):
    kinds = V2["COLLECTIVE"] if stratum == "strong_daily" else V2["COLLECTIVE"][:-1]
    if stratum == "strong_daily":
        kinds = kinds + V2["CONTEXT"]
    return {kind: (recipe, V2["candidates"](ref, kind, recipe, ref.test_start, len(ref.values), [seed, index]))
            for index, kind in enumerate(kinds)
            for recipe in (frozen_recipe(ref.source.name, stratum, kind, recipes),)}


def choose_intervals(ref, pools, seed, selected, expand):
    if not selected:
        selected = V2["allocate_context"](ref, {kind: (pool, seed) for kind, (_, pool) in pools.items()
                                               if kind in V2["CONTEXT"]})
    shared = np.zeros(len(ref.values), dtype=bool)
    for kind, items in selected.items():
        if kind in V2["CONTEXT"]:
            for item in items:
                shared[item.start:item.stop] = True
    for kind, (_, pool) in pools.items():
        previous = selected.setdefault(kind, [])
        if expand is not None and kind not in expand:
            continue
        contextual = kind in V2["CONTEXT"]
        if not expand and contextual:
            continue
        occupied = shared if contextual else np.zeros(len(ref.values), dtype=bool)
        for item in previous:
            occupied[item.start:item.stop] = True
        limit = V2["budget"](kind) * (2 if expand else 1)
        if limit <= len(previous):
            continue
        new = V2["pick"](pool, limit - len(previous), seed, occupied,
                         ref.hour_samples if contextual else ref.window)
        previous.extend(new)
        if contextual:
            for item in new:
                occupied[item.start:item.stop] = True
    return selected


def build(name, rows):
    point_spec = json.loads(inject_point.FROZEN.read_text())
    recipes = json.loads(FROZEN.read_text())["recipes"]
    references = []
    point_by_source = {}
    intervals = {}
    candidates = {}
    for index, row in enumerate(rows):
        ref = make_reference(row)
        seed = SEEDS[name] * 100 + index
        source = ref.source.name
        references.append((ref, seed))
        point_by_source[source] = list(point_cases(ref, seed, point_spec, 6, KEYS))
        pools = interval_pool(ref, row["stratum"], seed, recipes)
        chosen = choose_intervals(ref, pools, seed, {}, None)
        intervals[source] = (pools, chosen)
        candidates[source] = {kind: len({item.start for item in pool}) for kind, (_, pool) in pools.items()}

    def interval_cases():
        return [make_case(ref, kind, None, None, chosen[kind], seed, recipe)
                for ref, seed in references for pools, chosen in (intervals[ref.source.name],)
                for kind, (recipe, _) in pools.items() if chosen[kind]]

    initial = [case for group in point_by_source.values() for case in group] + interval_cases()
    initial_counts = count_events(initial)
    if name == "synth_dev2":
        return initial, initial_counts, candidates
    expand = {key for key, row in initial_counts.items() if row["passed"] < GOAL}
    contextual = [initial_counts[key] for key in V2["CONTEXT"]]
    if (sum(row["passed"] for row in contextual) < 60
            or len(set().union(*(set(row["passed_sources"]) for row in contextual))) < 5):
        expand.update(V2["CONTEXT"])
    for ref, seed in references:
        source = ref.source.name
        prior = point_by_source[source]
        prior.extend(list(point_cases(ref, seed, point_spec, 18, expand, prior)))
        if expand:
            pools, chosen = intervals[source]
            choose_intervals(ref, pools, seed, chosen, expand)
    final = [case for group in point_by_source.values() for case in group] + interval_cases()
    return final, initial_counts, candidates


def validate_cases(cases, spec):
    context = defaultdict(list)
    point_positions = defaultdict(set)
    for case in cases:
        ref, entry, frame, events = case.ref, case.entry, case.table, case.events
        normal = frame.label.eq(0).to_numpy()
        np.testing.assert_array_equal(frame.value[normal], ref.values[normal])
        assert all(row["start"] >= ref.test_start for row in events)
        kind = entry["injection_subtype"]
        if kind in STRENGTHS:
            assert all(row["stop"] - row["start"] == 1 for row in events)
            positions = np.array([row["start"] for row in events])
            mins = (positions[:, None] - positions)[np.tril_indices(len(positions), -1)] * ref.source.minutes
            assert (mins >= spec["min_spacing_hours"] * 60).all()
            for offset in spec["echo_offsets_hours"]:
                assert (np.abs(mins - offset * 60) > spec["echo_half_width_hours"] * 60).all()
            used = point_positions[(ref.source.name, case_key(entry))]
            assert used.isdisjoint(positions)
            used.update(positions)
        elif kind in V2["CONTEXT"]:
            context[ref.source.name].extend((row["start"], row["stop"], ref.hour_samples) for row in events)
        else:
            assert all(right["start"] - left["stop"] >= ref.window for left, right in zip(events, events[1:]))
    for intervals in context.values():
        intervals.sort()
        assert all(right[0] - left[1] >= left[2] for left, right in zip(intervals, intervals[1:]))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def generate(name):
    pool = {"synth_dev2": "dev", "synth_eval2": "eval"}[name]
    rows = [row for row in json.loads(select_sources_v3.SPLIT.read_text())["sources"] if row["pool"] == pool]
    final = select_sources_v3.SPLIT.parent / name
    cases, initial, candidates = build(name, rows)
    cases.sort(key=lambda case: case.entry["series_id"])
    validate_cases(cases, json.loads(inject_point.FROZEN.read_text()))
    with tempfile.TemporaryDirectory(prefix=f"{name}-") as directory:
        staged = Path(directory) / name
        series = staged / "series"
        series.mkdir(parents=True)
        for case in cases:
            case.table.to_csv(series / f"{case.entry['series_id']}.csv", index=False)
        event_rows = [event for case in cases for event in case.events]
        pd.DataFrame(event_rows, columns=V2["EVENT_COLUMNS"]).to_csv(staged / "events.csv", index=False)
        counts = count_events(cases)
        write_json(staged / "manifest.json",
                   dict(dataset=name, version="3.1", generator="scripts/inject_v3.py", seed=SEEDS[name],
                        series=[case.entry for case in cases], counts=counts, initial_counts=initial,
                        candidate_starts=candidates, sources=[row["source"] for row in rows]))
        print(f"{name}: {check_contract.check_dataset(staged)} (series, events)")
        if pool == "eval":
            write_json(staged / "LOCK.json",
                       dict(dataset=name, seed=SEEDS[name], inputs={str(path.relative_to(ROOT)): digest(path)
                                                                   for path in LOCK_INPUTS},
                            artifacts=hashes(staged)))
        if final.exists():
            if hashes(final) != hashes(staged) or (pool == "eval" and
                    digest(final / "LOCK.json") != digest(staged / "LOCK.json")):
                raise ValueError(f"{name} already exists and differs from the generated data")
            print(f"{name}: all existing hashes match")
        else:
            staged.rename(final)
    for kind, row in counts.items():
        print(f"{name} {kind}: {row['passed']}/{row['events']} passed, {len(row['passed_sources'])} sources")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=SEEDS, nargs="+", default=list(SEEDS))
    for name in parser.parse_args().dataset:
        generate(name)


if __name__ == "__main__":
    main()
