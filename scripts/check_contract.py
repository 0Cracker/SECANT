"""Check FRAMEWORK.md's evaluation-data contract for one or more dataset folders."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


SERIES_COLUMNS = {"timestamp", "value", "label", "anomaly_type", "subtype", "event_id", "split"}
EVENT_COLUMNS = {"series_id", "event_id", "start", "stop", "anomaly_type", "subtype", "params", "seed"}
SPLITS = ("train", "val", "test")
ANOMALIES = {"Point", "Collective", "Contextual", "Unclear"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    number = int(value)
    require(not isinstance(value, bool) and (isinstance(value, str) or value == number), f"noninteger value {value!r}")
    return number


def read_csv(path, expected):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    require(set(frame.columns) == expected, f"{path.name}: expected {sorted(expected)}, got {list(frame)}")
    return frame


def manifest_entries(manifest):
    entries = manifest["series"]
    if isinstance(entries, list):
        result = {entry["series_id"]: entry for entry in entries}
        require(len(result) == len(entries), "manifest: duplicate series_id")
        return result
    require(isinstance(entries, dict), "manifest: series must be a mapping or list")
    return entries


def split_bounds(entry, split):
    # Structured metadata and the flat v2 injection metadata describe the same boundaries.
    if "splits" in entry:
        return entry["splits"][split]
    return {"start": entry[f"{split}_start"], "stop": entry[f"{split}_stop"],
            "label_count": entry.get(f"{split}_anomaly_points")}


def check_series_metadata(entry, label, extra, frame, dates):
    require(bool(entry["source"]), "manifest: missing series source")
    minutes = float(entry["interval_minutes"])
    require(np.isfinite(minutes) and minutes > 0, "manifest: interval_minutes must be positive and finite")
    periods = entry.get("period_steps", {"day": entry.get("period_daily"), "week": entry.get("period_weekly")})
    for period, duration in (("day", 1440), ("week", 10080)):
        require(integer(periods[period]) == round(duration / minutes), f"manifest: incorrect {period} period")
    require(frame["split"].isin(SPLITS).all(), "unknown split")
    first = 0
    for split in SPLITS:
        bound = split_bounds(entry, split)
        start, stop = integer(bound["start"]), integer(bound["stop"])
        require(first == start < stop <= len(frame), f"manifest: invalid {split} bounds [{start}, {stop})")
        require(frame["split"].iloc[start:stop].eq(split).all(), f"{split}: CSV and manifest bounds disagree")
        if "start_timestamp" in bound:
            require(pd.to_datetime(bound["start_timestamp"], utc=True) == dates[start], f"{split}: start_timestamp disagrees")
        count = int(label[start:stop].sum())
        if bound.get("label_count") is not None or (split != "test" and count):
            require(bound.get("label_count") is not None and integer(bound["label_count"]) == count,
                    f"{split}: label_count absent or different from {count}")
        for name, data in extra.items():
            count_name = f"{name}_count"
            if count_name in bound or (name == "label_point" and split != "test" and data[start:stop].any()):
                require(count_name in bound and integer(bound[count_name]) == int(data[start:stop].sum()),
                        f"{split}: incorrect {count_name}")
        first = stop
    require(first == len(frame), "manifest: split bounds do not cover all rows")


def check_series(path, entry, extensions, events):
    frame = read_csv(path, SERIES_COLUMNS | set(extensions))
    dates = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], format="ISO8601", utc=True))
    require(not dates.hasnans and dates.is_monotonic_increasing and dates.is_unique,
            "timestamps must be present, strictly increasing and unique")
    values = pd.to_numeric(frame["value"], errors="raise").to_numpy(dtype=float)
    require(np.isfinite(values).all(), "values must be finite")
    require(frame["label"].isin(["0", "1"]).all(), "labels must be 0 or 1")
    label = frame["label"].eq("1").to_numpy()
    require(frame.loc[~label, "anomaly_type"].eq("normal").all(), "normal rows must have anomaly_type=normal")
    require(frame.loc[label, "anomaly_type"].isin(ANOMALIES).all(), "positive rows must have a valid anomaly_type")
    event_ids = frame["event_id"].map(integer).to_numpy()
    require((event_ids[~label] == 0).all() and (event_ids[label] > 0).all(), "event_id must be zero exactly on normal rows")
    extra = {}
    for name, definition in extensions.items():
        if definition["type"] == "binary":
            require(frame[name].isin(["0", "1"]).all(), f"{name} must be 0 or 1")
            extra[name] = frame[name].eq("1").to_numpy()
    check_series_metadata(entry, label, extra, frame, dates)
    require(not events["event_id"].map(integer).duplicated().any(), "duplicate event_id in events.csv")
    covered = np.zeros(len(frame), dtype=bool)
    for event in events.itertuples(index=False):
        event_id, start, stop = map(integer, (event.event_id, event.start, event.stop))
        require(event_id > 0 and 0 <= start < stop <= len(frame), f"event {event_id}: invalid bounds [{start}, {stop})")
        require(not covered[start:stop].any(), f"event {event_id}: overlapping events")
        require(label[start:stop].all() and (event_ids[start:stop] == event_id).all(),
                f"event {event_id}: interval and series labels disagree")
        block = frame.iloc[start:stop]
        require(block["anomaly_type"].eq(event.anomaly_type).all() and block["subtype"].eq(event.subtype).all(),
                f"event {event_id}: type or subtype differs between CSVs")
        require(isinstance(json.loads(event.params), dict), f"event {event_id}: params must be a JSON object")
        if event.seed:
            integer(event.seed)
        covered[start:stop] = True
    require(np.array_equal(label, covered), "events.csv does not cover every positive observation")


def check_dataset(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    generator = manifest["generator"]
    version = generator.get("version") if isinstance(generator, dict) else manifest.get("version")
    script = generator.get("script") if isinstance(generator, dict) else generator
    require(bool(script) and bool(version), "manifest: missing generator script or version")
    require(manifest.get("event_coordinates", "zero_based_row_offsets") == "zero_based_row_offsets",
            "events.csv must use zero-based, half-open row bounds")
    entries = manifest_entries(manifest)
    extensions = manifest.get("extra_columns", {})
    require(not SERIES_COLUMNS.intersection(extensions), "manifest: extra column duplicates a required column")
    require("label_point" not in extensions or extensions["label_point"]["type"] == "binary",
            "label_point extension must be binary")
    events = read_csv(folder / "events.csv", EVENT_COLUMNS)
    require(bool(entries), "manifest: no series entries")
    actual = {p.stem for p in (folder / "series").glob("*.csv")}
    require(set(entries) == actual, f"series files differ from manifest: {sorted(set(entries) ^ actual)}")
    require(set(events["series_id"]).issubset(entries), "events.csv refers to an unknown series")
    for series_id, entry in sorted(entries.items()):
        try:
            check_series(folder / "series" / f"{series_id}.csv", entry, extensions, events[events["series_id"].eq(series_id)])
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{series_id}: {error}") from error
    return len(entries), len(events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=Path, metavar="DATASET_FOLDER")
    args = parser.parse_args()
    failed = False
    for folder in args.datasets:
        try:
            series, events = check_dataset(folder)
            print(f"PASS contract {folder}: {series} series, {events} events")
        except (OSError, ValueError, KeyError, TypeError) as error:
            failed = True
            print(f"FAIL contract {folder}: {error}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
