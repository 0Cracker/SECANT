"""Read the selected clean source blocks and write train-only EDA."""

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
EDA = ROOT / "eda" / "sources"
SOURCES = {
    "nyc_taxi": ("nab", "realKnownCause/nyc_taxi.csv"),
    "api-01": ("cloud", "api-01.csv"),
    "purchase-03": ("cloud", "purchase-03.csv"),
    "outbound-13": ("cloud", "outbound-13.csv"),
    "aws_24ae8d": ("nab", "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv"),
    "aws_c6585a": ("nab", "realAWSCloudwatch/ec2_cpu_utilization_c6585a.csv"),
    "art_daily_small_noise": ("nab", "artificialNoAnomaly/art_daily_small_noise.csv"),
}


@dataclass(frozen=True)
class Source:
    name: str
    origin: str
    frame: pd.DataFrame
    minutes: int
    filled: int
    duplicates: int
    buffer_hours: int
    primary: bool

    @property
    def day(self):
        return 1440 // self.minutes

    @property
    def train_stop(self):
        return 3 * len(self.frame) // 5

    @property
    def test_start(self):
        return 3 * len(self.frame) // 4


def read_source(name):
    family, filename = SOURCES[name]
    buffer_hours = 6 if filename.startswith("realAWSCloudwatch/") else 0
    if family == "cloud":
        with ZipFile(DATA / "microsoft_cloud" / "microsoft_cloud.zip") as archive:
            member, = [part for part in archive.namelist() if part.endswith("/" + filename)]
            with archive.open(member) as handle:
                frame = pd.read_csv(handle)
        frame.columns = frame.columns.str.lower()
        origin = f"data/microsoft_cloud/microsoft_cloud.zip::{member}"
    else:
        path = DATA / "nab" / "data" / filename
        frame = pd.read_csv(path).assign(label=0)
        origin = str(path.relative_to(ROOT))
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True, format="mixed")
    if family == "nab":
        windows = json.loads((DATA / "nab" / "labels" / "combined_windows.json").read_text())
        margin = pd.Timedelta(hours=buffer_hours)
        for begin, end in windows[filename]:
            frame.loc[frame.timestamp.between(pd.Timestamp(begin, tz="UTC") - margin,
                                              pd.Timestamp(end, tz="UTC") + margin), "label"] = 1
    duplicates = int(frame.timestamp.duplicated().sum())
    frame = frame.groupby("timestamp", sort=True).agg(value=("value", "median"), label=("label", "max"))
    if not frame.label.isin((0, 1)).all():
        raise ValueError(f"{name}: nonbinary source label")
    step = frame.index.to_series().diff().dropna().mode().iloc[0]
    minutes = int(step / pd.Timedelta(minutes=1))
    if step != pd.Timedelta(minutes=minutes) or 60 % minutes:
        raise ValueError(f"{name}: unsupported native cadence {step}")
    # Split on labels, nonfinite values or any timestamp gap. A zero-fill path
    # meets the requested at-most-two-gap budget and never crosses label windows.
    valid = frame.label.eq(0).to_numpy() & np.isfinite(frame.value.to_numpy())
    gaps = frame.index.to_series().diff().iloc[1:].ne(step).to_numpy()
    cuts = np.flatnonzero(np.r_[True, gaps | ~valid[:-1] | ~valid[1:], True])
    start, stop = max(((a, b) for a, b in zip(cuts[:-1], cuts[1:]) if valid[a]),
                      key=lambda bounds: bounds[1] - bounds[0])
    block = frame.iloc[start:stop].reset_index()[["timestamp", "value"]]
    source = Source(name, origin, block, minutes, 0, duplicates, buffer_hours,
                    name != "art_daily_small_noise")
    if not valid[start:stop].all() or source.train_stop < 7 * source.day:
        if source.primary:
            raise ValueError(f"{name}: clean training block shorter than seven days")
    return source


def describe(source):
    train = source.frame.iloc[:source.train_stop]
    values = train.value
    stl = STL(values.to_numpy(), period=source.day, robust=True).fit()
    denominator = np.var(stl.seasonal + stl.resid)
    strength = max(0.0, 1 - np.var(stl.resid) / denominator) if denominator > 0 else 0.0
    slots = (train.timestamp.dt.hour * 60 + train.timestamp.dt.minute) // source.minutes
    cells = (train.timestamp.dt.day_of_week * source.day + slots).value_counts().reindex(
        range(7 * source.day), fill_value=0)
    previous = values.shift(1).rolling(max(2, 120 // source.minutes)).median()
    deviation = (values - previous).dropna()
    scale = 1.4826 * (deviation - deviation.median()).abs().median()
    spike_cut = deviation.median() + 6 * max(scale, 0.01 * values.std())
    spike_rate = (deviation > spike_cut).mean()
    return {
        "source": source.name, "origin": source.origin, "primary": source.primary,
        "start": source.frame.timestamp.iloc[0], "end": source.frame.timestamp.iloc[-1],
        "points": len(source.frame), "minutes": source.minutes, "train_points": len(train),
        "val_points": source.test_start - len(train), "test_points": len(source.frame) - source.test_start,
        "train_days": len(train) / source.day, "acf_day": values.autocorr(source.day),
        "acf_week": values.autocorr(7 * source.day), "stl_daily_strength": strength,
        "train_std": values.std(), "relative_std": values.std() / max(abs(values.median()), np.finfo(float).eps),
        "spikes_per_1000": 1000 * spike_rate, "week_cell_min": cells.min(), "week_cell_max": cells.max(),
        "week_cells_ge3": int(cells.ge(3).sum()), "filled": source.filled,
        "duplicates_collapsed_full": source.duplicates, "buffer_hours": source.buffer_hours,
    }


def write_eda(sources):
    EDA.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(describe(source) for source in sources)
    result.to_csv(EDA / "series.csv", index=False)
    for source in sources:
        data = source.frame
        train = data.iloc[:source.train_stop].copy()
        train["slot"] = train.timestamp.dt.hour * 60 + train.timestamp.dt.minute
        train["group"] = np.where(train.timestamp.dt.day_of_week.ge(5), "Weekend", "Weekday")
        fig, (overview, day) = plt.subplots(2, 1, figsize=(9, 4.8), layout="constrained")
        overview.plot(data.timestamp, data.value, color="#295f83", lw=0.65)
        for start in (source.train_stop, source.test_start):
            overview.axvline(data.timestamp.iloc[start], color="#a24835", ls="--", lw=1)
        overview.set(title=f"{source.name} · clean labeled block · {source.minutes} min", ylabel="Observed value")
        for group, rows in train.groupby("group"):
            profiles = rows.groupby("slot").value.quantile([0.25, 0.5, 0.75]).unstack()
            hours = profiles.index.to_numpy() / 60
            line, = day.plot(hours, profiles[0.5], lw=1.2, label=group)
            day.fill_between(hours, profiles[0.25], profiles[0.75], color=line.get_color(), alpha=0.15)
        day.set(xlabel="Hour of day (dataset clock, UTC convention)", ylabel="Training values",
                xticks=range(0, 25, 4))
        day.legend(frameon=False)
        fig.savefig(EDA / f"{source.name}.png", dpi=140)
        plt.close(fig)
    return result
