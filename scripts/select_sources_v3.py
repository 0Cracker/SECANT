"""Select and split SECANT v3 source blocks before generating anomalies."""

import json
import random
import re
import runpy
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "data/eval/source_split.json"
CLOUD_EDA = ROOT / "eda/microsoft_cloud/series.csv"
NAB_EDA = ROOT / "eda/nab/files.csv"
ORIGINS = runpy.run_path(str(ROOT / "scripts/inject_sources.py"))
LEGACY = {
    "strong_daily": ("nyc_taxi", "api-01", "purchase-03", "outbound-13"),
    "weak_cpu": ("aws_24ae8d", "aws_c6585a"),
}
CLOUD_MIN = {"train_clean_max_days": 10, "acf_daily": .45, "stl_daily_strength": .50}
CPU_PATTERN = r"realAWSCloudwatch/(?:ec2|rds)_cpu_utilization_([a-f0-9]+)\.csv"
CPU_MIN_DAYS = 3
CPU_BUFFER_HOURS = 6
EVAL_MIN = {"strong_daily": 7, "weak_cpu": 2}
SEED = 20261210


def read_source(name, family, filename):
    if re.fullmatch(CPU_PATTERN, filename):
        return read_cpu_block(name, filename)
    # The legacy reader already implements the same selection policy for the
    # hourly Cloud sources and taxi.
    ORIGINS["SOURCES"][name] = (family, filename)
    return ORIGINS["read_source"](name)


def read_cpu_block(name, filename):
    path = ROOT / "data/nab/data" / filename
    data = pd.read_csv(path)
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True, format="mixed")
    duplicates = int(data.timestamp.duplicated().sum())
    data = data.groupby("timestamp", as_index=False, sort=True).value.median()
    deltas = data.timestamp.diff()
    step = deltas.mode().iat[0]
    minutes = int(step / pd.Timedelta(minutes=1))
    if step != pd.Timedelta(minutes=minutes) or 60 % minutes:
        raise ValueError(f"{name}: unsupported native cadence {step}")
    official = json.loads((ROOT / "data/nab/labels/combined_windows.json").read_text())
    margin = pd.Timedelta(hours=CPU_BUFFER_HOURS)
    normal = np.isfinite(data.value.to_numpy())
    for begin, end in official[filename]:
        normal &= ~data.timestamp.between(pd.Timestamp(begin, tz="UTC") - margin,
                                          pd.Timestamp(end, tz="UTC") + margin).to_numpy()
    cuts = np.flatnonzero(np.r_[True, (deltas.iloc[1:] != step) | ~normal[:-1] | ~normal[1:], True])
    start, stop = max(((a, b) for a, b in zip(cuts[:-1], cuts[1:]) if normal[a]),
                      key=lambda bounds: bounds[1] - bounds[0])
    return ORIGINS["Source"](name, str(path.relative_to(ROOT)), data.iloc[start:stop].reset_index(drop=True),
                             minutes, 0, duplicates, CPU_BUFFER_HOURS, True)


def select():
    selected = {}
    rejected = []

    def register(name, family, filename, stratum, evidence=None, source=None):
        if source is None:
            source = read_source(name, family, filename)
        frame = pd.DataFrame([ORIGINS["describe"](source)]).astype(object)
        row = frame.where(frame.notna(), None).to_dict("records")[0]
        row = {key: row[key] for key in ("origin", "minutes", "train_points", "train_days",
                                        "acf_day", "acf_week", "stl_daily_strength",
                                        "spikes_per_1000", "week_cells_ge3", "buffer_hours", "points")}
        selected[name] = dict(source=name, family=family, filename=filename, stratum=stratum,
                              selection_eda=evidence, **row)

    cloud = pd.read_csv(CLOUD_EDA)
    eligible = cloud[list(CLOUD_MIN)].ge(pd.Series(CLOUD_MIN)).all(axis=1)
    for row in cloud.loc[eligible].sort_values("series").to_dict("records"):
        name = row["series"]
        register(name, "cloud", f"{name}.csv", "strong_daily", {key: row[key] for key in CLOUD_MIN})
    for name in LEGACY["strong_daily"]:
        if name not in selected:
            register(name, *ORIGINS["SOURCES"][name], "strong_daily")

    nab = pd.read_csv(NAB_EDA)
    for filename in sorted(nab.file):
        match = re.fullmatch(CPU_PATTERN, filename)
        if match is None:
            continue
        name = f"aws_{match[1]}"
        source = read_source(name, "nab", filename)
        train_days = source.train_stop / source.day
        if train_days >= CPU_MIN_DAYS or name in LEGACY["weak_cpu"]:
            register(name, "nab", filename, "weak_cpu", source=source)
        else:
            rejected.append(dict(source=name, filename=filename, train_days=train_days,
                                 reason=f"clean training block shorter than {CPU_MIN_DAYS} days"))

    rng = random.Random(SEED)
    for stratum, minimum in EVAL_MIN.items():
        names = sorted(name for name, row in selected.items()
                       if row["stratum"] == stratum and name not in LEGACY[stratum])
        rng.shuffle(names)
        held_out = set(names[:minimum])
        for name, row in selected.items():
            if row["stratum"] == stratum:
                row["pool"] = "eval" if name in held_out else "dev"
    return {
        "seed": SEED,
        "version": "3.1",
        "rules": {"cloud_eda_minimum": CLOUD_MIN, "cpu_path_regex": CPU_PATTERN,
                  "cpu_window_buffer_hours": CPU_BUFFER_HOURS, "cpu_min_train_days": CPU_MIN_DAYS,
                  "train_fraction": .60, "eval_minimum": EVAL_MIN, "legacy_dev": LEGACY,
                  "split": "Shuffle sorted new IDs independently by stratum; take the first IDs up to its minimum."},
        "counts": {pool: {stratum: sum(row["pool"] == pool and row["stratum"] == stratum
                                      for row in selected.values()) for stratum in EVAL_MIN}
                   for pool in ("dev", "eval")},
        "sources": [selected[name] for name in sorted(selected)],
        "rejected_cpu": rejected,
    }


def main():
    report = select()
    SPLIT.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(report["counts"], sort_keys=True))
    for stratum, minimum in EVAL_MIN.items():
        if report["counts"]["eval"][stratum] < minimum:
            print(f"SHORTFALL: {stratum} eval {report['counts']['eval'][stratum]}/{minimum}")


if __name__ == "__main__":
    main()
