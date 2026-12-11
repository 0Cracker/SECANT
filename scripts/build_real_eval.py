"""Build the frozen real-data benchmark from local, pinned source snapshots."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import zip_longest
import json
from pathlib import Path
import random
import runpy

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT / "eda" / "real_eval"
EVAL = ROOT / "data" / "eval"
BUILD_VERSION = "1.0.0"
NAB_REV = "ea702d75cc2258d9d7dd35ca8e5e2539d71f3140"
MS_REV = "6a07a53c2fac495fb6831811df4c980d6c04bd10"
AUDIT_SEED = 20261209
MAX_SERIES = 40
MIN_TRAIN_ROWS = 96
DAY = 86_400
SPLITS = ("train", "val", "test")
TYPES = ("Point", "Collective", "Contextual", "Unclear")
EVENT_FIELDS = ["series_id", "event_id", "start", "stop", "anomaly_type", "subtype", "params", "seed"]


@dataclass
class Event:
    start: int
    stop: int
    kind: str
    subtype: str
    params: dict


@dataclass
class Series:
    dataset: str
    series_id: str
    source: str
    domain: str
    step: int
    frame: pd.DataFrame
    events: list[Event] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def timestamps(values):
    return pd.to_datetime(values, utc=True, format="mixed")


def split_name(frame, start, stop):
    splits = frame["split"].iloc[start:stop].unique()
    return splits[0] if len(splits) == 1 else "boundary"


def longest_normal_run(frame, step):
    normal = frame.loc[
        frame["split"].eq("train") & frame["label"].eq(0) & np.isfinite(frame["value"]),
        "timestamp",
    ]
    if normal.empty:
        return 0
    breaks = normal.diff().ne(pd.Timedelta(seconds=step))
    return int(breaks.cumsum().value_counts().max())


def selection_entry(series):
    train = series.frame.loc[series.frame["split"].eq("train")]
    normal = train["label"].eq(0) & np.isfinite(train["value"])
    if "label_point" in train:
        normal &= train["label_point"].eq(0)
    return {
        "dataset": series.dataset, "series_id": series.series_id, "source": series.source,
        "domain": series.domain, "step_minutes": series.step / 60,
        "train_rows": len(train), "train_normal_rows": int(normal.sum()),
        "min_train_normal_rows": max(MIN_TRAIN_ROWS, DAY // series.step),
        "train_longest_normal_rows": longest_normal_run(series.frame, series.step),
        "test_whole_events": sum(e.params["split"] == "test" for e in series.events),
    }


def nab_candidates():
    source = ROOT / "data" / "nab"
    files = pd.read_csv(ROOT / "eda/nab/files.csv")
    files = files[files["group"].isin(["realAWSCloudwatch", "realKnownCause"])]
    windows = pd.read_csv(ROOT / "eda/nab/windows.csv", keep_default_na=False)
    reviews = pd.read_csv(ROOT / "eda/nab/manual_review.csv", keep_default_na=False).set_index(["file", "window"])
    official = json.loads((source / "labels/combined_windows.json").read_text())
    anchors = json.loads((source / "labels/combined_labels.json").read_text())
    for info in files.sort_values("file").itertuples(index=False):
        original = pd.read_csv(source / "data" / info.file)
        original["timestamp"] = timestamps(original["timestamp"])
        grouped = original.groupby("timestamp", sort=True, as_index=False)["value"].median()
        series = Series("real_nab", Path(info.file).stem, info.file, info.group, info.modal_step_s, grouped)
        dates = pd.DatetimeIndex(grouped["timestamp"])
        val, test = timestamps([info.val_from_timestamp, info.test_from_timestamp])
        grouped["split"] = np.select([dates < val, dates < test], ["train", "val"], default="test")
        point_dates = timestamps(anchors[info.file])
        grouped["label_point"] = dates.isin(point_dates).astype(int)
        if grouped["label_point"].sum() != len(point_dates):
            raise ValueError(f"{info.file}: an official representative timestamp is missing")
        grouped["label"] = 0
        series.metadata = {
            "raw_duplicate_rows_removed": len(original) - len(grouped),
            "raw_backwards_intervals": info.backward_intervals,
            "recommended_raw_row_counts": dict(zip(SPLITS, [info.train_rows, info.val_rows, info.test_rows])),
        }
        matches = windows.loc[windows["file"].eq(info.file)]
        if len(matches) != len(official[info.file]):
            raise ValueError(f"{info.file}: EDA windows differ from source")
        for row, (first, last) in zip(matches.itertuples(index=False), official[info.file]):
            first, last = timestamps([first, last])
            if (first, last) != tuple(timestamps([row.window_start_timestamp, row.window_end_timestamp])):
                raise ValueError(f"{info.file}: EDA timestamps differ from source")
            start, stop = dates.searchsorted([first, last], side="left")
            stop += 1  # NAB includes the observation at the right endpoint.
            if grouped["label"].iloc[start:stop].any():
                raise ValueError(f"{info.file}: overlapping official windows")
            grouped.loc[start:stop - 1, "label"] = 1
            prior = reviews.loc[(info.file, row.window)]
            if prior.type != row.type:
                raise ValueError(f"{info.file}: conflicting W1 reviews for window {row.window}")
            kind = "Unclear" if row.type == "판단불가" else row.type
            params = {
                "source_event": f"w{row.window:02d}", "split": split_name(grouped, start, stop),
                "evidence_start": timestamps([row.evidence_start_timestamp])[0].isoformat(),
                "evidence_last": timestamps([row.evidence_end_timestamp])[0].isoformat(),
                "note": prior.review_note, "boundary_provenance": "NAB scoring window",
            }
            series.events.append(Event(start, stop, kind, "", params))
        yield series


def microsoft_candidates():
    w2 = runpy.run_path(str(ROOT / "scripts" / "eda_microsoft_cloud.py"))
    event_table = pd.read_csv(ROOT / "eda/microsoft_cloud/events.csv")
    source_groups = dict(iter(event_table.groupby("series")))
    for name, domain, raw in w2["read_microsoft"]():
        source = w2["prepare"](name, domain, raw)
        time = source.time
        duration = int(time[-1] - time[0]) + source.step
        # Integer form of the W2 elapsed-time 60/20/20 comparisons.
        elapsed_times_five = 5 * (time - time[0])
        split = np.select([elapsed_times_five < 3 * duration, elapsed_times_five < 4 * duration],
                          ["train", "val"], default="test")
        frame = pd.DataFrame({"timestamp": pd.to_datetime(time, unit="s", utc=True),
                              "value": source.values, "label": source.labels, "split": split})
        series = Series("real_microsoft", name, f"data/{domain}/{name}.csv", domain, source.step, frame)
        series.metadata = {"raw_duplicate_rows_removed": source.duplicate_rows,
                           "raw_nonfinite_values": source.null_value_rows,
                           "nominal_elapsed_seconds": duration}
        event_runs = w2["runs"](source.labels == 1, time, source.step)
        rows = source_groups.get(name, event_table.iloc[:0])
        if list(rows[["start_row", "stop_row_exclusive"]].itertuples(index=False, name=None)) != event_runs:
            raise ValueError(f"{name}: EDA events differ from original positive runs")
        for row in rows.itertuples(index=False):
            start, stop = row.start_row, row.stop_row_exclusive
            subset = split_name(frame, start, stop)
            if subset != ("val" if row.split == "validation" else row.split):
                raise ValueError(f"{row.event}: split differs from W2")
            params = {"source_event": row.event, "split": subset, "w2_type": row.type,
                      "adjacent_gap": bool(row.adjacent_gap), "series_edge": bool(row.series_edge),
                      "boundary_provenance": "consecutive source labeled observations"}
            series.events.append(Event(start, stop, "Unclear", "", params))
        yield series


def select_series():
    roster = []
    nab = []
    for series in nab_candidates():
        row = selection_entry(series)
        enough = row["train_normal_rows"] >= row["min_train_normal_rows"]
        row["decision"] = "selected" if enough else "insufficient_train_normal"
        roster.append(row)
        if enough:
            nab.append(series)

    by_domain = defaultdict(list)
    for series in microsoft_candidates():
        row = selection_entry(series)
        reasons = []
        if row["train_normal_rows"] < row["min_train_normal_rows"]:
            reasons.append("insufficient_train_normal")
        if row["train_longest_normal_rows"] < DAY // series.step:
            reasons.append("no_contiguous_normal_train_day")
        if row["test_whole_events"] == 0:
            reasons.append("no_complete_source_test_event")
        row["decision"] = ";".join(reasons) if reasons else "domain_round_robin_budget"
        roster.append(row)
        if not reasons:
            by_domain[series.domain].append((series, row))
    groups = [sorted(by_domain[key], key=lambda pair: pair[0].series_id) for key in sorted(by_domain)]
    ordered = [pair for round_ in zip_longest(*groups) for pair in round_ if pair is not None]
    microsoft = []
    for series, row in ordered[:MAX_SERIES - len(nab)]:
        row["decision"] = "selected"
        microsoft.append(series)
    return sorted(nab + microsoft, key=lambda s: (s.dataset, s.series_id)), pd.DataFrame(roster)


def five_minute(frame):
    frame = frame.assign(bin=frame["timestamp"].dt.floor("5min"))
    return frame.groupby(["split", "bin"], sort=False, as_index=False).agg(
        value=("value", "mean"), label=("label", "max"),
    ).rename(columns={"bin": "timestamp"})


def event_bins(series, event):
    frame = series.frame
    part = frame.iloc[event.start:event.stop]
    return pd.MultiIndex.from_arrays([part["split"], part["timestamp"].dt.floor("5min")]).unique()


def draw_signal(ax, frame, present, step):
    positions = np.flatnonzero(present)
    pad = min(90, max(14, len(positions)))
    first, last = positions[0], positions[-1]
    view = frame.iloc[max(0, first - pad):last + pad + 1]
    x = (view["timestamp"] - frame["timestamp"].iloc[first]).dt.total_seconds() / 60
    view_positive = present[view.index]
    focused = view["timestamp"].diff().dt.total_seconds().ne(step).to_numpy()
    cuts = np.r_[np.flatnonzero(focused), len(view)]
    for left, right in zip(cuts, cuts[1:]):
        ax.plot(x.iloc[left:right], view["value"].iloc[left:right], color="#283f58", lw=0.8, marker=".", ms=2)
    other = view["label"].eq(1) & ~view_positive
    ax.scatter(x[other], view.loc[other, "value"], c="#98a7b5", s=8, zorder=3)
    ax.axvspan(x[view_positive].min() - step / 120, x[view_positive].max() + step / 120,
               color="#ec9329", alpha=0.20)
    ax.scatter(x[view_positive], view.loc[view_positive, "value"], c="#b45913", s=8, zorder=4)
    if "label_point" in view:
        points = view["label_point"].eq(1)
        ax.scatter(x[points], view.loc[points, "value"], c="#a91445", marker="D", s=22, zorder=5)
    ax.grid(axis="y", alpha=0.22)
    ax.set_xlabel("minutes from event start", fontsize=8)
    ax.tick_params(labelsize=8)


def draw_cases(cases, out, prefix, *, paired=False, show_kind=True):
    columns = 2 if paired else 1
    for page in range(0, len(cases), 5):
        subset = cases[page:page + 5]
        fig, axes = plt.subplots(len(subset), columns, figsize=(13, 2.8 * len(subset)), squeeze=False,
                                 constrained_layout=True, dpi=115)
        for index, ((series, event), row) in enumerate(zip(subset, axes), page + 1):
            present = np.zeros(len(series.frame), dtype=bool)
            present[event.start:event.stop] = True
            draw_signal(row[0], series.frame, present, series.step)
            if event.kind == "Contextual" and show_kind:
                frame = series.frame
                normal = frame.loc[frame["split"].eq("train") & frame["label"].eq(0), ["timestamp", "value"]]
                peers = normal.set_index("timestamp")["value"]
                pad = min(90, max(14, event.stop - event.start))
                view = frame["timestamp"].iloc[max(0, event.start - pad):event.stop + pad]
                x = (view - frame["timestamp"].iloc[event.start]).dt.total_seconds() / 60
                for week in range(1, (view.iloc[-1] - frame["timestamp"].iloc[0]).days // 7 + 1):
                    y = peers.reindex(view - pd.Timedelta(weeks=week)).to_numpy()
                    row[0].plot(x, y, color="#627abc", alpha=0.19, lw=0.65, zorder=0)
            identifier = event.params["source_event"]
            kind = f" | {event.kind}" if show_kind else ""
            row[0].set_title(f"{index:02d}  {series.series_id} / {identifier} ({event.stop - event.start} rows){kind}",
                             loc="left", fontsize=10)
            if paired:
                coarse = five_minute(series.frame)
                mask = pd.MultiIndex.from_frame(coarse[["split", "timestamp"]]).isin(event_bins(series, event))
                draw_signal(row[1], coarse, mask, 300)
                row[1].set_title(f"5 min | {mask.sum()} labeled bins | {identifier}", loc="left", fontsize=10)
        fig.savefig(out / f"{prefix}_{page // 5 + 1:02d}.png")
        plt.close(fig)


def apply_reviews(selected, sample):
    reviews = pd.read_csv(EDA / "microsoft_type_review.csv", keep_default_na=False).set_index("source_event")
    cases = [(series, event) for series in selected if series.dataset == "real_microsoft"
             for event in series.events if series.frame["split"].iloc[event.stop - 1] == "test"]
    if not reviews.index.is_unique or set(reviews.index) != {event.params["source_event"] for _, event in cases}:
        raise ValueError("Microsoft review entries must match the fixed test roster")
    w1 = runpy.run_path(str(ROOT / "scripts/eda_nab.py"))
    for series, event in cases:
        row = reviews.loc[event.params["source_event"]]
        start = event.start + int(row.core_offset)
        stop = start + int(row.core_rows)
        if row.anomaly_type not in TYPES or not event.start <= start < stop <= event.stop:
            raise ValueError(f"Invalid visual review: {row.name}")
        event.kind, event.subtype = row.anomaly_type, row.subtype
        frame = series.frame
        evidence = frame["timestamp"].iloc[start:stop]
        event.params.update(note=row.note, evidence_start=evidence.iloc[0].isoformat(),
                            evidence_last=evidence.iloc[-1].isoformat())
        values = frame["value"].to_numpy()
        core = values[start:stop]
        normal = frame["label"].eq(0).to_numpy() & np.isfinite(values)
        lo, hi = np.quantile(values[normal], [0.01, 0.99])
        within = (lo <= core) & (core <= hi)
        if event.kind == "Point":
            neighbors = np.arange(len(frame))
            nearby = normal & (neighbors >= start - 12) & (neighbors < stop + 12)
            z = w1["max_absolute_z"](core, values[nearby])
            if len(core) > 2 or not (z > 4 or (z >= 3 and not within.all())):
                raise ValueError(f"W1 Point evidence is insufficient: {row.name}")
            event.params["local_max_abs_z"] = float(z) if np.isfinite(z) else "inf"
        if event.kind == "Collective" and len(core) < 3:
            raise ValueError(f"W1 Collective evidence is too short: {row.name}")
    for series in selected:
        for event in series.events:
            if series.dataset == "real_microsoft" and series.frame["split"].iloc[event.stop - 1] != "test":
                event.params["note"] = "학습·검증용 원 라벨 보존. 유형은 검수 범위 밖이다."
            if event.kind == "Contextual":
                check_contextual_evidence(series, event)

    audit = pd.read_csv(EDA / "audit_input.csv")
    keys = [(series.dataset, series.series_id, event.params["source_event"]) for series, event in sample]
    written = list(audit[["dataset", "series_id", "source_event"]].itertuples(index=False, name=None))
    if keys != written:
        raise ValueError("Visual audit entries must match the seeded sample in order")


def check_contextual_evidence(series, event):
    # Compare ranks against raw peer observations, without producing a calendar prediction.
    frame = series.frame
    day = frame["timestamp"].dt
    phase = day.day_of_week * DAY + day.hour * 3600 + day.minute * 60 + day.second
    start, last = timestamps([event.params["evidence_start"], event.params["evidence_last"]])
    core = frame["timestamp"].between(start, last)
    normal = frame["label"].eq(0) & frame["value"].notna()
    if "label_point" in frame:
        normal &= frame["label_point"].eq(0)
    train = normal & frame["split"].eq("train")
    peers = {key: group.to_numpy() for key, group in frame.loc[train, "value"].groupby(phase[train])}
    support = []
    for key, value in zip(phase[core], frame.loc[core, "value"]):
        group = peers.get(key, np.array([]))
        rank_tail = max(np.mean(value < group), np.mean(value > group)) if len(group) else 0.0
        support.append((len(group), rank_tail >= 0.90))
    min_peers = min(count for count, _ in support)
    tail_rate = float(np.mean([tail for _, tail in support]))
    lo, hi = frame.loc[normal, "value"].quantile([0.01, 0.99])
    in_range = float(frame.loc[core, "value"].between(lo, hi).mean())
    if in_range < 0.8 or min_peers < 4 or tail_rate < 0.5:
        raise ValueError(f"W1 visual Contextual evidence is insufficient: {series.series_id} {event.params['source_event']}")
    event.params.update(normal_range_fraction=in_range, normal_q01=float(lo), normal_q99=float(hi),
                        phase_min_peers=min_peers, phase_tail_fraction=tail_rate)


def write_evidence(selected, sample):
    audit = pd.read_csv(EDA / "audit_input.csv")
    audit.insert(0, "sample", np.arange(1, len(sample) + 1))
    audit["anomaly_type"] = [event.kind for _, event in sample]
    audit["figure"] = [f"audit_{i // 5 + 1:02d}.png" for i in range(len(sample))]
    audit.to_csv(EDA / "visual_audit.csv", index=False)
    draw_cases(sample, EDA, "audit")

    paired = resample_cases(selected)
    review = pd.read_csv(EDA / "resample_review_input.csv").set_index("source_event")
    if not review.index.is_unique or set(review.index) != {event.params["source_event"] for _, event in paired}:
        raise ValueError("Resampling review must cover all selected one-minute test events")
    resampled = {series.series_id: five_minute(series.frame) for series in selected if series.step == 60}
    rows = []
    for i, (series, event) in enumerate(paired):
        source_event = event.params["source_event"]
        coarse = resampled[series.series_id]
        bins = pd.MultiIndex.from_frame(coarse[["split", "timestamp"]])
        mask = bins.isin(event_bins(series, event))
        row = review.loc[source_event]
        raw = series.frame["value"].iloc[event.start:event.stop]
        rows.append({"source_event": source_event, "fine_type": event.kind, "coarse_type": row.coarse_anomaly_type,
                     "changed": event.kind != row.coarse_anomaly_type, "source_rows": len(raw),
                     "coarse_positive_rows": int(mask.sum()), "source_peak": raw.max(),
                     "coarse_peak": coarse.loc[mask, "value"].max(), "figure": f"resample_{i // 5 + 1:02d}.png",
                     "note": row.note})
    pd.DataFrame(rows).to_csv(EDA / "resampling.csv", index=False)
    draw_cases(paired, EDA, "resample", paired=True)
    boundary = [(series, event) for series in selected for event in series.events
                if event.params["split"] == "boundary" and series.frame["split"].iloc[event.stop - 1] == "test"]
    draw_cases(boundary, EDA, "boundary")
    counts = []
    for series in selected:
        frame = series.frame
        values = frame.groupby("split")["label"].agg(["size", "sum"])
        cases = [event for event in series.events if event.params["split"] == "test"]
        kind_counts = Counter(event.kind for event in cases)
        counts.append({"dataset": series.dataset, "series_id": series.series_id, "source": series.source,
                       "step_minutes": series.step / 60,
                       **{f"{s}_rows": int(values.loc[s, "size"]) for s in SPLITS},
                       **{f"{s}_positive_rows": int(values.loc[s, "sum"]) for s in SPLITS},
                       **{kind: kind_counts[kind] for kind in TYPES},
                       "boundary_events": sum(e.params["split"] == "boundary" for e in series.events),
                       "test_edge_events": sum(e.params.get("series_edge", False) for e in cases),
                       "test_gap_adjacent_events": sum(e.params.get("adjacent_gap", False) for e in cases),
                       "test_point_label_rows": int(frame.loc[frame["split"].eq("test"), "label_point"].sum())
                       if series.dataset == "real_nab" else 0})
    pd.DataFrame(counts).to_csv(EDA / "summary.csv", index=False)
    write_diagnostics(selected, resampled)


def write_diagnostics(selected, resampled):
    cases = test_cases(selected)
    overlap_counts = []
    for scope in ("dataset", "domain"):
        for exclude_edge in (False, True):
            intervals = defaultdict(list)
            for series, event in cases:
                if exclude_edge and event.params.get("series_edge", False):
                    continue
                dates = series.frame["timestamp"]
                end = dates.iloc[event.stop - 1] + pd.Timedelta(seconds=series.step)
                key = (series.dataset, series.domain if scope == "domain" else "", event.kind)
                intervals[key].append((dates.iloc[event.start], end))
            counts = Counter()
            for (dataset, _, kind), spans in intervals.items():
                previous = None
                for start, stop in sorted(spans):
                    if previous is None or start >= previous:
                        counts[dataset, kind] += 1
                        previous = stop
                    else:
                        previous = max(previous, stop)
            for (dataset, kind), count in sorted(counts.items()):
                overlap_counts.append({"scope": scope, "exclude_series_edge": exclude_edge,
                                       "dataset": dataset, "anomaly_type": kind, "groups": count})

    by_id = {series.series_id: series for series in selected}
    raw = by_id["ec2_cpu_utilization_24ae8d"].frame
    q99 = float(raw.loc[raw["split"].eq("train"), "value"].quantile(0.99))
    test = raw.loc[raw["split"].eq("test")]
    spike = test["label"].eq(0) & test["label_point"].eq(0) & test["value"].gt(q99)
    run = spike.ne(spike.shift(fill_value=False)).cumsum()
    short = int(spike[spike].groupby(run[spike]).size().isin([1, 2]).sum())
    amounts = {}
    for series_id, coarse in resampled.items():
        single = coarse.loc[coarse["split"].eq("test")]
        positive = single["label"].eq(1)
        new_run = ~positive.shift(fill_value=False) | single["timestamp"].diff().ne(pd.Timedelta(minutes=5))
        amounts[series_id] = {"source_rows": len(by_id[series_id].frame), "coarse_rows": len(coarse),
                              "source_test_events": sum(s.series_id == series_id for s, _ in cases),
                              "coarse_test_events": int((positive & new_run).sum())}
    diagnostics = {"overlap_groups": overlap_counts, "resampling_totals": amounts,
                   "24ae8d": {"normal_train_q99": q99, "test_normal_1_or_2_row_excursions": short}}
    (EDA / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")


def write_dataset(dataset, items):
    output = EVAL / dataset
    (output / "series").mkdir(parents=True, exist_ok=True)
    surplus = {path.stem for path in (output / "series").glob("*.csv")} - {s.series_id for s in items}
    if surplus:
        raise ValueError(f"{output}: unexpected existing series {sorted(surplus)}")
    nab = dataset == "real_nab"
    manifest = {
        "schema_version": 1, "dataset": dataset, "event_coordinates": "zero_based_row_offsets",
        "timestamp_timezone": "UTC (source timestamps without timezone interpreted as UTC)",
        "generator": {"script": "scripts/build_real_eval.py", "version": BUILD_VERSION},
        "source_revision": NAB_REV if nab else MS_REV,
        "source_repository": "https://github.com/numenta/NAB" if nab else "https://github.com/microsoft/cloud-monitoring-dataset",
        "type_rule": "W1 visual morphology; verify contextual shapes with empirical ranks of raw training peers",
        "value_policy": "Sort and take duplicate medians; causal last finite value within the same split for missing values only; no inserted timestamps or resampling",
        "series": {},
    }
    if nab:
        manifest["extra_columns"] = {"label_point": {"type": "binary", "meaning": "Official representative timestamp indicator"}}
    rows = []
    for series in items:
        frame = series.frame
        missing = frame["value"].isna()
        imputed_rows = [int(index) for index in frame.index[missing]]
        if imputed_rows:
            frame["value"] = frame.groupby("split", sort=False)["value"].ffill()
            if frame["value"].isna().any():
                raise ValueError(f"{series.series_id}: no earlier finite observation in split for causal fill")
        frame["anomaly_type"] = "normal"
        frame["subtype"] = ""
        frame["event_id"] = 0
        for event_id, event in enumerate(series.events, 1):
            frame.loc[event.start:event.stop - 1, ["anomaly_type", "subtype", "event_id"]] = [event.kind, event.subtype, event_id]
            rows.append([series.series_id, event_id, event.start, event.stop, event.kind, event.subtype,
                         json.dumps(event.params, ensure_ascii=False, sort_keys=True), ""])
        counts = {}
        for split in SPLITS:
            part = frame.loc[frame["split"].eq(split)]
            counts[split] = {"start": int(part.index[0]), "stop": int(part.index[-1]) + 1,
                             "start_timestamp": part["timestamp"].iloc[0].isoformat(),
                             "label_count": int(part["label"].sum())}
            if nab:
                counts[split]["label_point_count"] = int(part["label_point"].sum())
        manifest["series"][series.series_id] = {
            "source": series.source, "domain": series.domain, "interval_minutes": series.step / 60,
            "period_steps": {"day": DAY // series.step, "week": 7 * DAY // series.step},
            "splits": counts, "imputed_value_rows": imputed_rows, **series.metadata,
        }
        cols = ["timestamp", "value", "label", "anomaly_type", "subtype", "event_id", "split"]
        if nab:
            cols.append("label_point")
        frame.to_csv(output / "series" / f"{series.series_id}.csv", columns=cols, index=False)
    pd.DataFrame(rows, columns=EVENT_FIELDS).to_csv(output / "events.csv", index=False)
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")


def test_cases(selected):
    return [(series, event) for series in selected for event in series.events if event.params["split"] == "test"]


def resample_cases(selected):
    return [(series, event) for series, event in test_cases(selected) if series.dataset == "real_microsoft" and series.step == 60]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-inputs", type=Path, help="Draw unlabeled review charts in this directory and exit")
    args = parser.parse_args()
    selected, roster = select_series()
    cases = test_cases(selected)
    sample = random.Random(AUDIT_SEED).sample(cases, 20)
    ms = [(series, event) for series, event in cases if series.dataset == "real_microsoft"]
    if args.review_inputs:
        args.review_inputs.mkdir(parents=True, exist_ok=True)
        roster.to_csv(args.review_inputs / "selection.csv", index=False)
        draw_cases(ms, args.review_inputs, "ms", show_kind=False)
        draw_cases(resample_cases(selected), args.review_inputs, "paired", paired=True, show_kind=False)
        draw_cases(sample, args.review_inputs, "audit", show_kind=False)
        return

    apply_reviews(selected, sample)
    roster.to_csv(EDA / "selection.csv", index=False)
    write_evidence(selected, sample)
    for dataset in sorted({s.dataset for s in selected}):
        write_dataset(dataset, [s for s in selected if s.dataset == dataset])
    print(f"Built {len(selected)} series, test events: {dict(Counter(e.kind for _, e in cases))}")


if __name__ == "__main__":
    main()
