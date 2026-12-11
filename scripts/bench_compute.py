"""Reproduce SECANT's per-job training and CPU throughput measurements."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import prepare_series
from src.models import LEARNED_MODELS
from src.train import Settings, fit


NAB_PATHS = {
    "taxi": "realKnownCause/nyc_taxi.csv",
    "ec2": "realAWSCloudwatch/ec2_cpu_utilization_fe7f93.csv",
    "temperature": "realKnownCause/machine_temperature_system_failure.csv",
}
DATASETS = (*NAB_PATHS, "sine50k")
BASE = Settings(epochs=20, patience=5)
BUDGET = replace(BASE, epochs=40)
DAY_WINDOWS = {"taxi": 48, "ec2": 288, "temperature": 288, "sine50k": 1440}


@lru_cache(maxsize=len(DATASETS))
def dataset(name):
    if name == "sine50k":
        t = np.arange(50_000)
        rng = np.random.default_rng(20261209)
        values = np.sin(2 * np.pi * t / 1440) + 0.25 * np.sin(2 * np.pi * t / 10080)
        frame = pd.DataFrame({
            "timestamp": pd.date_range("2026-01-01", periods=len(t), freq="1min", tz="UTC"),
            "value": values + rng.normal(0, 0.15, size=len(t)),
        })
        windows = []
        original_rows = len(frame)
    else:
        nab = ROOT / "data" / "nab"
        relative = NAB_PATHS[name]
        frame = pd.read_csv(nab / "data" / relative)
        original_rows = len(frame)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], format="ISO8601", utc=True)
        frame = frame.groupby("timestamp", as_index=False)["value"].mean()
        windows = json.loads((nab / "labels" / "combined_windows.json").read_text())[relative]
    frame["event_id"] = 0
    for event_id, (start, stop) in enumerate(windows, 1):
        mask = frame.timestamp.between(pd.Timestamp(start, tz="UTC"), pd.Timestamp(stop, tz="UTC"))
        frame.loc[mask, "event_id"] = event_id
    frame["label"] = frame.event_id.ne(0).astype(int)
    frame["anomaly_type"] = np.where(frame.label, "Unclear", "normal")
    frame["subtype"] = ""
    n = len(frame)
    train_stop, val_stop = 3 * n // 5, 4 * n // 5
    frame["split"] = np.repeat(("train", "val", "test"), (train_stop, val_stop - train_stop, n - val_stop))
    return prepare_series(frame), original_rows


def worker_init(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def trial(data, model, profile, settings, *, time_limit=None):
    series, _ = dataset(data)
    row = {
        "dataset": data, "model": model, "profile": profile,
        "threads": torch.get_num_threads(), **asdict(settings),
    }
    started = perf_counter()
    try:
        result = fit(series, model, settings, time_limit=time_limit)
    except (RuntimeError, ValueError) as error:
        row.update({
            "seconds": perf_counter() - started, "status": "error", "error": str(error),
        })
    else:
        row.update({
            "seconds": result.seconds, "status": result.stop_reason, "error": "",
            "epochs_done": len(result.history), "best_epoch": result.best_epoch,
            "train_windows": result.train_windows, "val_windows": result.val_windows,
            "last_epoch_train_windows": result.history[-1]["trained_windows"],
            "val_loss": result.best_validation["val_loss"],
            "val_point_mse": result.best_validation["val_point_mse"],
        })
    return row


def warmup(device):
    series, _ = dataset("ec2")
    for model in LEARNED_MODELS:
        fit(series, model, replace(BASE, window=8, batch_size=64, epochs=1, train_cap=64, device=device))


def trial_grid(devices):
    for device, model, data in product(devices, LEARNED_MODELS, DATASETS):
        yield data, model, "reference", replace(BASE, device=device)
    factors = {
        "batch64": {"batch_size": 64}, "batch256": {"batch_size": 256},
        "w96": {"window": 96}, "hidden64": {"hidden": 64},
        "epochs40": {"epochs": 40}, "cap2500": {"train_cap": 2500},
        "uncapped": {"train_cap": None},
    }
    for model, (profile, changes) in product(LEARNED_MODELS, factors.items()):
        # Long series expose the effect of an uncapped sample when all short data fit in 5k.
        data = "sine50k" if profile in ("uncapped", "cap2500") else "taxi"
        yield data, model, profile, replace(BASE, **changes)
    for data, model in product(DATASETS[1:], LEARNED_MODELS):
        for profile, window in (("short48", 48), ("day", DAY_WINDOWS[data])):
            yield data, model, profile, replace(BASE, window=window, epochs=3)


FIELDS = (
    "dataset", "model", "profile", "threads", *asdict(BASE), "seconds",
    "status", "error", "epochs_done", "best_epoch", "train_windows", "val_windows",
    "last_epoch_train_windows", "val_loss", "val_point_mse",
)


def sweep(output, devices, reference_only):
    warmups = {}
    for device in devices:
        start = perf_counter()
        warmup(device)
        warmups[device] = perf_counter() - start
    with (output / "training.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for data, model, profile, settings in trial_grid(devices):
            if reference_only and profile != "reference":
                continue
            row = trial(data, model, profile, settings, time_limit=50)
            writer.writerow(row)
            handle.flush()
            print(f"{profile} {data} {model} {settings.device}: "
                  f"{row['seconds']:.2f}s {row['status']}", flush=True)
    return warmups


def parallel_job(job):
    data, model, settings = job
    return trial(data, model, "throughput", settings)


def make_jobs(jobs_per_model):
    return [(DATASETS[(seed + index) % len(DATASETS)], model, replace(BASE, seed=seed))
            for seed in range(jobs_per_model) for index, model in enumerate(LEARNED_MODELS)]


def batch_summary(rows, started):
    elapsed = perf_counter() - started
    valid = [row for row in rows if row["status"] != "error"]
    seconds = [row["seconds"] for row in valid]
    return {
        "jobs": len(rows), "completed": len(valid), "batch_seconds": elapsed,
        "jobs_per_minute": len(valid) * 60 / elapsed,
        "median_job_seconds": median(seconds) if seconds else None,
        "slowest_job_seconds": max(seconds, default=None),
    }


def throughput(output, jobs_per_model):
    jobs = make_jobs(jobs_per_model)
    fields = ("processes", "pool_threads", *FIELDS)
    batches = []
    with (output / "throughput_jobs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for processes, threads in ((1, 1), (1, 2), (1, 4), (4, 1), (8, 1), (4, 2)):
            start = perf_counter()
            with ProcessPoolExecutor(
                max_workers=processes, mp_context=mp.get_context("spawn"),
                initializer=worker_init, initargs=(threads,),
            ) as executor:
                rows = list(executor.map(parallel_job, jobs))
            batch = {"processes": processes, "threads": threads, **batch_summary(rows, start)}
            writer.writerows({"processes": processes, "pool_threads": threads, **row} for row in rows)
            handle.flush()
            batches.append(batch)
            print(batch, flush=True)
    pd.DataFrame(batches).to_csv(output / "throughput.csv", index=False)


def run_route(jobs, routing, processes=3, threads=1):
    mps_models = {"lstm", "lstm_ae", "context_lstm"}
    mps_jobs = [(data, model, replace(settings, device="mps")) for data, model, settings in jobs
                if routing == "mps_only" or (routing == "cpu_mps" and model in mps_models)]
    cpu_jobs = [job for job in jobs
                if routing == "cpu_only" or (routing == "cpu_mps" and job[1] not in mps_models)]
    pool_options = {"mp_context": mp.get_context("spawn"), "initializer": worker_init}
    start = perf_counter()
    if mps_jobs:
        with ProcessPoolExecutor(max_workers=1, initargs=(1,), **pool_options) as mps_pool:
            mps_rows = mps_pool.map(parallel_job, mps_jobs)
            if cpu_jobs:
                with ProcessPoolExecutor(max_workers=processes, initargs=(threads,), **pool_options) as cpu_pool:
                    rows = list(cpu_pool.map(parallel_job, cpu_jobs)) + list(mps_rows)
            else:
                rows = list(mps_rows)
    else:
        with ProcessPoolExecutor(max_workers=processes, initargs=(threads,), **pool_options) as cpu_pool:
            rows = list(cpu_pool.map(parallel_job, cpu_jobs))
    batch = {
        "routing": routing, "cpu_processes": processes if cpu_jobs else 0,
        "cpu_threads": threads if cpu_jobs else 0, "mps_processes": int(bool(mps_jobs)),
        **batch_summary(rows, start),
    }
    return batch, [{"routing": routing, **row} for row in rows]


def budget_throughput(output, devices):
    """Recheck loss and throughput for the wider epoch cap before recommending it."""
    previous = pd.read_csv(output / "throughput.csv")
    eligible = previous.query("completed == jobs and slowest_job_seconds <= 60")
    cpu_profile = eligible.loc[eligible.jobs_per_minute.idxmax()]
    schedules = [("cpu_only", int(cpu_profile.processes), int(cpu_profile.threads))]
    if "mps" in devices:
        schedules.extend([("mps_only", 0, 0), ("cpu_mps", 3, 1)])
    jobs = [(data, model, BUDGET) for data, model in product(DATASETS, LEARNED_MODELS)]
    batches, all_rows = [], []
    for routing, processes, threads in schedules:
        batch, rows = run_route(jobs, routing, processes, threads)
        batches.append(batch)
        all_rows.extend(rows)
        print(batch, flush=True)
    pd.DataFrame(batches).to_csv(output / "budget_throughput.csv", index=False)
    pd.DataFrame(all_rows).to_csv(output / "budget_jobs.csv", index=False)


def dataset_summary():
    rows = {}
    for name in DATASETS:
        series, raw_rows = dataset(name)
        rows[name] = {
            "raw_rows": raw_rows, "rows": len(series.values), "day_window": DAY_WINDOWS[name],
            "splits": series.frame.groupby("split")["label"].agg(rows="size", anomalies="sum").to_dict("index"),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "eda" / "bench_compute")
    parser.add_argument("--phase", choices=("all", "sweep", "throughput", "budget"), default="all")
    parser.add_argument("--devices", nargs="+", choices=("cpu", "mps"), default=("cpu", "mps"))
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--jobs-per-model", type=int, default=3)
    args = parser.parse_args()
    if args.jobs_per_model < 1:
        parser.error("--jobs-per-model must be positive")
    if "mps" in args.devices and args.phase != "throughput" and not torch.backends.mps.is_available():
        parser.error("MPS unavailable, use --devices cpu on this machine")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase in ("all", "sweep"):
        worker_init(1)
        warmups = sweep(args.output, args.devices, args.reference_only)
        metadata = {
            "system": platform.platform(), "python": platform.python_version(),
            "torch": torch.__version__, "logical_cpus": os.cpu_count(),
            "warmup_seconds": warmups, "datasets": dataset_summary(),
        }
        (args.output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if args.phase in ("all", "throughput"):
        throughput(args.output, args.jobs_per_model)
    if args.phase in ("all", "budget"):
        budget_throughput(args.output, args.devices)


if __name__ == "__main__":
    main()
