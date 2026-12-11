"""Inventory the public univariate TAB, TSB-AD-U and UCR releases."""

import argparse
import re
import shutil
import struct
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "eda" / "bench"
TAB_URL = "https://drive.usercontent.google.com/download?id=1V5BAHWBKU8uih3hE1R7WdF6_crZlIbQT&export=download&confirm=t"
TAB_META = "dataset/anomaly_detect/DETECT_META.csv"
TAB_DATA = "dataset/anomaly_detect/data/"
TSB_URL = "https://www.thedatum.org/datasets/TSB-AD-U.zip"
TSB_LISTS = "https://raw.githubusercontent.com/TheDatumOrg/TSB-AD/main/Datasets/File_List/"
UCR_URL = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip"
TSB_FILE = re.compile(r"\d+_(?P<source>.*?)_id_\d+_(?P<domain>.*?)_tr_(?P<train>\d+)_1st_(?P<first>\d+)\.csv")
UCR_FILE = re.compile(r"\d+_UCR_Anomaly_(.*)_(\d+)_(\d+)_(\d+)\.txt", re.IGNORECASE)


def download(url, destination):
    if destination.exists():
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, timeout=(15, 60), stream=True) as response:
        response.raise_for_status()
        with partial.open("wb") as output:
            for block in response.iter_content(1024 * 1024):
                output.write(block)
    partial.replace(destination)


def tab_range(start, stop):
    """Fetch an inclusive HTTP byte range, validating the server's response."""
    for attempt in range(3):
        try:
            with requests.get(TAB_URL, headers={"Range": f"bytes={start}-{stop}"},
                              timeout=(15, 60), stream=True) as response:
                response.raise_for_status()
                actual = response.headers.get("Content-Range", "")
                if response.status_code != 206 or not actual.startswith(f"bytes {start}-{stop}/"):
                    raise ValueError(f"TAB server did not honor byte range {start}-{stop}: {actual}")
                block = response.content
                if len(block) != stop - start + 1:
                    raise ValueError(f"TAB byte range {start}-{stop} was truncated")
                return start, block
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def tab_groups(entries, selected, central_offset):
    """Coalesce nearby univariate members across small archive bookkeeping gaps."""
    groups = []
    pending = []
    stop = 0
    for index, entry in enumerate(entries):
        if entry.filename not in selected:
            if pending and entry.filename.startswith(TAB_DATA) and not entry.is_dir():
                groups.append((group_start, stop, pending))
                pending = []
            continue
        start = entry.header_offset
        next_offset = entries[index + 1].header_offset if index + 1 < len(entries) else central_offset
        next_stop = next_offset - 1
        # Adjacent Apple resource entries are small. Large gaps are skipped.
        if pending and (start - stop > 1024 or next_stop - group_start > 8 * 1024 ** 2):
            groups.append((group_start, stop, pending))
            pending = []
        if not pending:
            group_start = start
        pending.append(entry)
        stop = next_stop
    if pending:
        groups.append((group_start, stop, pending))
    return groups


def store_zip_entry(archive, entry, destination):
    # Open an explicit member and write to a local basename. Never extract arbitrary paths.
    partial = destination.with_suffix(destination.suffix + ".part")
    with archive.open(entry) as source, partial.open("wb") as output:
        shutil.copyfileobj(source, output)
    partial.replace(destination)


def fetch_tab():
    folder = DATA / "tab"
    series = folder / "series"
    series.mkdir(parents=True, exist_ok=True)
    # ZIP end record and central directory locate each member without downloading
    # TAB's multivariate data. The Drive object size is read from a one-byte probe.
    with requests.get(TAB_URL, headers={"Range": "bytes=0-0"}, stream=True, timeout=30) as probe:
        probe.raise_for_status()
        if probe.status_code != 206:
            raise ValueError("TAB Drive endpoint lacks byte-range support")
        size = int(probe.headers["Content-Range"].split("/")[-1])
    start, tail = tab_range(max(0, size - 65557), size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    if eocd < 0:
        raise ValueError("TAB end-of-central-directory record missing")
    central_offset = struct.unpack_from("<L", tail, eocd + 16)[0]
    if central_offset < start:
        start, tail = tab_range(central_offset, size - 1)
    with tempfile.TemporaryFile(dir=folder) as sparse:
        sparse.seek(start)
        sparse.write(tail)
        with ZipFile(sparse) as archive:
            entries = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
            meta_group = tab_groups(entries, {TAB_META}, central_offset)[0]
            start, block = tab_range(*meta_group[:2])
            sparse.seek(start)
            sparse.write(block)
            with archive.open(TAB_META) as handle:
                all_meta = pd.read_csv(handle)
            meta = all_meta[all_meta.if_univariate].copy()
            index_path = folder / "DETECT_META.csv"
            meta.to_csv(index_path, index=False)
            selected = set()
            for name in meta.file_name:
                if PurePosixPath(name).name != name or not name.endswith(".csv"):
                    raise ValueError(f"Invalid TAB data filename {name!r}")
                entry = archive.getinfo(TAB_DATA + name)
                if not (series / name).exists() or (series / name).stat().st_size != entry.file_size:
                    selected.add(entry.filename)
            groups = tab_groups(entries, selected, central_offset)
            print(f"TAB archive={size:,} bytes; univariate={len(meta):,}; remaining={len(selected):,}; "
                  f"ranges={len(groups):,}; transfer={sum(b - a + 1 for a, b, _ in groups):,} bytes", flush=True)
            workers = 12
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for first in range(0, len(groups), workers):
                    batch = groups[first:first + workers]
                    futures = [pool.submit(tab_range, a, b) for a, b, _ in batch]
                    for future, (_, _, members) in zip(futures, batch):
                        offset, block = future.result()
                        sparse.seek(offset)
                        sparse.write(block)
                        for entry in members:
                            store_zip_entry(archive, entry, series / PurePosixPath(entry.filename).name)
            print(f"TAB stored {len(meta):,} univariate series", flush=True)


def fetch_tsb():
    tsb = DATA / "tsb_ad"
    tsb.mkdir(parents=True, exist_ok=True)
    download(TSB_URL, tsb / "TSB-AD-U.zip")
    for filename in ("TSB-AD-U-Eva.csv", "TSB-AD-U-Tuning.csv", "TSB-AD-U-Eva-Full.csv"):
        download(TSB_LISTS + filename, tsb / filename)


def fetch_ucr():
    ucr = DATA / "ucr"
    ucr_series = ucr / "series"
    ucr_series.mkdir(parents=True, exist_ok=True)
    if len(list(ucr_series.glob("*.txt"))) == 250:
        return
    with tempfile.TemporaryDirectory(dir=ucr) as temporary:
        archive_path = Path(temporary) / "UCR_TimeSeriesAnomalyDatasets2021.zip"
        download(UCR_URL, archive_path)
        with ZipFile(archive_path) as archive:
            entries = []
            for entry in archive.infolist():
                member = PurePosixPath(entry.filename)
                if member.parent.name == "UCR_Anomaly_FullData" and UCR_FILE.fullmatch(member.name):
                    entries.append((entry, member.name))
            if len(entries) != 250 or len({name for _, name in entries}) != 250:
                raise ValueError("UCR archive does not contain the expected 250 distinct series")
            for entry, basename in entries:
                store_zip_entry(archive, entry, ucr_series / basename)
    print(f"UCR stored {len(entries):,} plain-text series", flush=True)


def tab_series():
    folder = DATA / "tab"
    metadata = pd.read_csv(folder / "DETECT_META.csv")
    for row in metadata[metadata.if_univariate].itertuples(index=False):
        table = pd.read_csv(folder / "series" / row.file_name, dtype={"date": str})
        mask = table.cols == "label"
        feature = table.loc[~mask]
        label = table.loc[mask]
        if feature.cols.nunique() != 1 or not np.array_equal(feature.date, label.date):
            raise ValueError(f"Unaligned TAB data and labels for {row.file_name}")
        yield row.file_name, row.dataset_name, row.type_value.lower(), row.train_lens, feature.data, label.data


def tsb_series():
    folder = DATA / "tsb_ad"
    with ZipFile(folder / "TSB-AD-U.zip") as archive:
        for name in sorted(archive.namelist()):
            basename = PurePosixPath(name).name
            if not basename.endswith(".csv"):
                continue
            info = TSB_FILE.fullmatch(basename)
            if info is None:
                raise ValueError(f"Unrecognized TSB-AD-U filename {basename}")
            with archive.open(name) as handle:
                table = pd.read_csv(handle)
            if set(table) != {"Data", "Label"}:
                raise ValueError(f"Unrecognized TSB-AD-U schema for {basename}")
            yield basename, info['source'], None, int(info['train']), table.Data, table.Label


def ucr_series():
    names = sorted((DATA / "ucr" / "series").glob("*.txt"))
    if not names:
        raise FileNotFoundError("UCR data missing. Run with --fetch first.")
    for path in names:
        info = UCR_FILE.fullmatch(path.name)
        if info is None:
            raise ValueError(f"Unrecognized UCR filename {path.name}")
        # The authors' slides define 1-based inclusive anomaly bounds, and a
        # training prefix from index 1 up to and including the given train count.
        train, start, end = map(int, info.groups()[1:])
        values = np.fromstring(path.read_text(encoding="ascii"), sep=" ")
        if not 1 <= train < start <= end <= len(values):
            raise ValueError(f"UCR bounds outside the release series: {path.name} has {len(values)} samples")
        labels = np.zeros(len(values), dtype=np.int8)
        labels[start - 1:end] = 1
        yield path.name, "UCR", None, train, values, labels


def distribution(values, name):
    values = np.asarray(values)
    if not values.size:
        return dict.fromkeys(f"{name}_{key}" for key in ("min", "p25", "median", "p75", "p95", "max"))
    quantiles = np.quantile(values, [0, 0.25, 0.5, 0.75, 0.95, 1])
    return {f"{name}_{key}": value for key, value in zip(("min", "p25", "median", "p75", "p95", "max"), quantiles)}


def summarize(benchmark, iterator):
    series_rows, events = [], []
    for name, source, type_value, train, values, labels in iterator:
        values = np.asarray(values, dtype=float)
        labels = np.asarray(labels)
        if not np.isin(labels, (0, 1)).all() or not 0 < train < len(labels):
            raise ValueError(f"Invalid labels or train bounds for {benchmark}/{name}")
        labels = labels.astype(np.int8)
        boundaries = np.flatnonzero(np.diff(labels, prepend=0, append=0)).reshape(-1, 2)
        total_positive = int(labels.sum())
        train_positive = int(labels[:train].sum())
        series_rows.append({
            "benchmark": benchmark, "file": name, "source": source, "series_type": type_value,
            "length": len(labels), "train_length": train, "positives": total_positive,
            "train_positives": train_positive, "test_positives": total_positive - train_positive,
            "events": len(boundaries), "nonfinite_values": int((~np.isfinite(values)).sum()),
        })
        events.extend((benchmark, name, start, stop, stop - start) for start, stop in boundaries)
    return pd.DataFrame(series_rows), pd.DataFrame(events, columns=["benchmark", "file", "start", "stop", "length"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="download the public univariate releases first")
    parser.add_argument("--bench", nargs="+", choices=("tab", "tsb_ad", "ucr"), default=("tab", "tsb_ad", "ucr"))
    args = parser.parse_args()
    if args.fetch:
        if "tab" in args.bench:
            fetch_tab()
        if "tsb_ad" in args.bench:
            fetch_tsb()
        if "ucr" in args.bench:
            fetch_ucr()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    all_series, all_events, summary, histograms = [], [], [], []
    readers = {"tab": tab_series, "tsb_ad": tsb_series, "ucr": ucr_series}
    for key in args.bench:
        series, events = summarize(key, readers[key]())
        all_series.append(series)
        all_events.append(events)
        row = {
            "benchmark": key, "series": len(series), "source_groups": series.source.nunique(),
            "samples": series.length.sum(), "positive_samples": series.positives.sum(),
            "positive_pct": 100 * series.positives.sum() / series.length.sum(),
            "per_series_mean_positive_pct": 100 * (series.positives / series.length).mean(),
            "events": len(events), "one_sample_events": events.length.eq(1).sum(),
            "train_with_positives": series.train_positives.gt(0).sum(),
            "test_without_positives": series.test_positives.eq(0).sum(),
            "nonfinite_series": series.nonfinite_values.gt(0).sum(),
        }
        row.update(distribution(series.length, "length"))
        row.update(distribution(series.train_length, "train_length"))
        row.update(distribution(events.length, "event_length"))
        summary.append(row)
        counts = events.length.value_counts().sort_index().rename_axis("event_length").reset_index(name="events")
        histograms.append(counts.assign(benchmark=key))
        print(f"{key}: {row['series']:,} series, {row['samples']:,} samples, "
              f"{row['events']:,} events, {row['positive_pct']:.4f}% anomalous samples", flush=True)
    series = pd.concat(all_series, ignore_index=True)
    series.to_csv(OUTPUT / "series.csv", index=False)
    pd.concat(all_events, ignore_index=True).to_csv(OUTPUT / "events.csv", index=False)
    pd.DataFrame(summary).to_csv(OUTPUT / "summary.csv", index=False)
    pd.concat(histograms, ignore_index=True).to_csv(OUTPUT / "event_length_histogram.csv", index=False)
    series.groupby(["benchmark", "source"], as_index=False).agg(
        series=("file", "size"), events=("events", "sum"),
    ).to_csv(OUTPUT / "by_source.csv", index=False)
    if "tab" in args.bench:
        tab = series[series.benchmark.eq("tab")]
        tab.groupby("series_type", as_index=False).agg(
            series=("file", "size"), events_in_series=("events", "sum"),
            series_with_clean_train=("train_positives", lambda values: values.eq(0).sum()),
        ).to_csv(OUTPUT / "tab_types.csv", index=False)


if __name__ == "__main__":
    main()
