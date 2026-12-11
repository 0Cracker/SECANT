"""Run configured fit groups, writing only raw scores and training metadata."""

import argparse
import csv
import fcntl
import hashlib
import json
import logging
import math
import multiprocessing as mp
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import yaml

from src.data import load_series
from src.models import BASELINES, DEFAULT_LATENT, LEARNED_MODELS, RECONSTRUCTION, baseline_scores
from src.rq1_models import RQ1_VARIANTS, fit_rq1, score_rq1
from src.rq2_models import CALENDAR_SEGMENT_STATISTICS, RQ2_AUTOENCODERS
from src.rq2_train import fit_autoencoder, score_autoencoder, score_calendar_segment_statistics
from src.rq3_models import FORECAST_VARIANTS
from src.rq3_train import fit_forecast, score_forecast
from src.train import Settings, fit, learned_scores

LOG = logging.getLogger("secant.run")
HORIZONS = ("2h", "12h", "24h")
CONTEXT_VARIANTS = {"context_lstm_calendar": "calendar", "context_lstm_lags": "lags"}
MAX_WINDOW = 96


def window_steps(horizon, interval_minutes):
    if horizon not in HORIZONS or not math.isfinite(interval_minutes) or interval_minutes <= 0:
        raise ValueError(f"invalid window duration or sampling interval: {horizon}, {interval_minutes}")
    return min(MAX_WINDOW, math.ceil(int(horizon[:-1]) * 60 / interval_minutes))


def read_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict):
        raise ValueError("expected a YAML configuration mapping")
    return config


def safe_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name) or name in (".", ".."):
        raise ValueError(f"invalid name: {name!r}")
    return name


def manifest_entries(folder):
    entries = json.loads((folder / "manifest.json").read_text())["series"]
    if isinstance(entries, list):
        grouped = {entry["series_id"]: entry for entry in entries}
        if len(grouped) != len(entries):
            raise ValueError(f"{folder}: duplicate series_id")
        return grouped
    return entries


def train_val_bytes(payload):
    """Read split names through the CSV parser while preserving original record bytes."""
    lines = payload.splitlines(keepends=True)
    rows = csv.reader(line.decode("utf-8") for line in lines)
    split_index = next(rows).index("split")
    end = rows.line_num
    for row in rows:
        if row[split_index] == "test":
            break
        if row[split_index] not in ("train", "val"):
            raise ValueError(f"unexpected split: {row[split_index]}")
        end = rows.line_num
    return b"".join(lines[:end])


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def signature(data):
    return checksum(json.dumps(data, sort_keys=True, allow_nan=False).encode())


def model_spec(spec, horizons):
    spec = {"id": spec} if isinstance(spec, str) else spec
    model = safe_name(spec["id"])
    base = "context_lstm" if model in CONTEXT_VARIANTS else model
    if model in RQ1_VARIANTS:
        base = RQ1_VARIANTS[model].base
    if model in RQ2_AUTOENCODERS:
        base = "lstm_ae"
    if model == CALENDAR_SEGMENT_STATISTICS:
        base = "segment_statistics"
    if model in FORECAST_VARIANTS:
        base = "context_lstm" if FORECAST_VARIANTS[model].calendar else "lstm"
    latent = spec.get("latent")
    if "base" in spec:
        base = spec["base"]
    if model in RQ1_VARIANTS and base != RQ1_VARIANTS[model].base:
        raise ValueError(f"{model}: base must be {RQ1_VARIANTS[model].base}")
    if model in RQ2_AUTOENCODERS and base != "lstm_ae":
        raise ValueError(f"{model}: base must be lstm_ae")
    if model == CALENDAR_SEGMENT_STATISTICS and base != "segment_statistics":
        raise ValueError(f"{model}: base must be segment_statistics")
    if model in FORECAST_VARIANTS and base != ("context_lstm" if FORECAST_VARIANTS[model].calendar else "lstm"):
        raise ValueError(f"{model}: incompatible forecast base {base}")
    if base not in LEARNED_MODELS + BASELINES:
        raise ValueError(f"unknown model: {base}")
    if base in RECONSTRUCTION:
        latent = DEFAULT_LATENT if latent is None else latent
        if type(latent) is not int or latent < 1:
            raise ValueError(f"{model}: latent must be a positive integer")
    elif latent is not None:
        raise ValueError(f"{model}: latent only applies to reconstruction models")
    if model in FORECAST_VARIANTS and FORECAST_VARIANTS[model].calendar:
        return model, base, "calendar", latent, spec.get("horizons", horizons)
    if model in RQ1_VARIANTS:
        return model, base, RQ1_VARIANTS[model].context, latent, spec.get("horizons", horizons)
    return model, base, CONTEXT_VARIANTS.get(model, "full"), latent, spec.get("horizons", horizons)


def candidate_windows(horizons, interval, latent):
    steps = {horizon: window_steps(horizon, interval) for horizon in horizons}
    return {horizon: window for horizon, window in steps.items() if latent is None or window > latent}


@dataclass(frozen=True)
class Member:
    series_id: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class Part:
    output: Path
    members: tuple[Member, ...]


@dataclass(frozen=True)
class Job:
    group: str
    fit_sha256: str
    model: str
    base: str
    settings: Settings
    untrained: bool
    fit_only: bool
    issue: str | None
    parts: tuple[Part, ...]


def jobs_for(config, data_root, results_root):
    """Coalesce durations that yield identical W and shared synthetic fit groups."""
    name = safe_name(config["experiment"])
    horizons = tuple(config.get("horizons", HORIZONS))
    devices = config.get("devices", {})
    mps_models = set(devices.get("mps_models", ("lstm", "lstm_ae", "context_lstm")))
    mps = int(devices.get("mps_workers", 1)) if torch.backends.mps.is_available() else 0
    mps = max(0, mps)
    cpu_key = "cpu_workers" if mps else "cpu_fallback_workers"
    cpu_default = 3 if mps else devices.get("cpu_workers", 8)
    cpu_count = int(devices.get(cpu_key, cpu_default))
    if cpu_count < 1:
        raise ValueError("at least one CPU worker is required")
    seeds = tuple(config.get("seeds", (0, 1, 2)))
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    models = [model_spec(spec, horizons) for spec in config["models"]]
    training = {"layers": 2, "dropout": 0.1, **config.get("training", {})}
    combine = defaultdict(list)
    for dataset_spec in config["datasets"]:
        dataset_spec = {"id": dataset_spec} if isinstance(dataset_spec, str) else dataset_spec
        dataset = safe_name(dataset_spec["id"])
        folder = data_root / dataset
        fit_only = dataset_spec.get("fit_only", False)
        groups = {}
        issues = {}
        for series_id, entry in sorted(manifest_entries(folder).items()):
            if dataset_spec.get("val_anomalies_only") and not entry["splits"]["val"]["label_count"]:
                continue
            group = series_id if dataset.startswith("real_") else entry["fit_group"]
            path = folder / "series" / f"{safe_name(series_id)}.csv"
            payload = path.read_bytes()
            fit_bytes = train_val_bytes(payload)
            interval = float(entry["interval_minutes"])
            if group not in groups:
                groups[group] = (interval, fit_bytes, [])
            original_interval, original_bytes, members = groups[group]
            if (interval, fit_bytes) != (original_interval, original_bytes):
                issues[group] = f"{dataset}/{group}: train/val bytes or interval differ in {series_id}"
            members.append(Member(series_id, path, checksum(payload)))
        for group, (interval, fit_bytes, members) in groups.items():
            fit_hash = checksum(fit_bytes)
            for model, base, context, latent, model_horizons in models:
                learned = base in LEARNED_MODELS
                if fit_only and not learned:
                    continue
                device = "mps" if mps and (model in mps_models or base in mps_models) else "cpu"
                run_seeds = dataset_spec.get("seeds", seeds) if learned else seeds[:1]
                valid_windows = candidate_windows(model_horizons, interval, latent)
                if len(valid_windows) < len(model_horizons):
                    dropped = sorted(set(model_horizons) - valid_windows.keys())
                    LOG.info("Ineligible %s/%s/%s at %g min with latent=%d: %s", dataset, group, model,
                             interval, latent, ", ".join(dropped))
                for window in sorted(set(valid_windows.values())):
                    for seed in run_seeds:
                        for minimum in dataset_spec.get("min_best_epochs", [training.get("min_best_epoch", 1)]):
                            for untrained in (False, True) if learned and config.get("untrained") and not fit_only else (False,):
                                settings = Settings(**{
                                    **training, "seed": seed, "window": window, "device": device,
                                    "context": context, "latent": latent, "min_best_epoch": minimum,
                                })
                                if model in RQ2_AUTOENCODERS and RQ2_AUTOENCODERS[model].hidden is not None:
                                    settings = replace(settings, hidden=RQ2_AUTOENCODERS[model].hidden)
                                model_id = f"{model}_untrained" if untrained else model
                                if fit_only:
                                    output = results_root / "fit_checks" / name / f"min{minimum}" / dataset
                                else:
                                    output = results_root / "scores" / dataset
                                output = output / model_id / f"w{window}" / f"seed{seed}.parquet"
                                shared_group = f"{dataset}/{group}" if dataset.startswith("real_") else group
                                key = shared_group, fit_hash, model_id, base, settings, untrained, fit_only, issues.get(group)
                                combine[key].append(Part(output, tuple(members)))
    return [Job(*key, tuple(parts)) for key, parts in combine.items()], cpu_count, mps


def part_metadata(job, part):
    metadata = {
        "fit_group": job.group, "fit_sha256": job.fit_sha256, "model": job.model,
        "base_model": job.base, "settings": asdict(job.settings), "untrained": job.untrained,
        "members": {member.series_id: member.sha256 for member in part.members},
    }
    if job.base in RECONSTRUCTION:
        metadata["algorithm"] = "normal_coordinate_window_validation"
    elif job.base == "calendar_median":
        metadata["algorithm"] = "slot_scaled_absolute_residual"
    if job.base in LEARNED_MODELS:
        metadata["training_schedule"] = "adaptive_batch_20_updates"
    return metadata


def fragment_path(job, part):
    return part.output.parent / ".groups" / part.output.stem / f"{signature(part_metadata(job, part))}.parquet"


def atomic_write(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda tmp: tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"))


def complete(path, expected, *, fit_only=False):
    saved = read_sidecar(path, fit_only)
    return saved is not None and saved.get("signature") == expected


def read_sidecar(path, fit_only):
    if not fit_only and not path.is_file():
        return None
    try:
        return json.loads(path.with_suffix(".json").read_text())
    except (OSError, ValueError):
        return None


def expected_groups_present(saved, expected):
    return saved is not None and expected.issubset({group["signature"] for group in saved.get("groups", [])})


@lru_cache(maxsize=128)
def cached_series(path, expected_hash):
    if checksum(path.read_bytes()) != expected_hash:
        raise ValueError(f"input changed after planning: {path}")
    return load_series(path)


def worker_init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def execute(job):
    if job.issue:
        raise ValueError(job.issue)
    start = perf_counter()
    settings = job.settings
    member = job.parts[0].members[0]
    representative = cached_series(member.path, member.sha256)
    learned = job.base in LEARNED_MODELS
    variant = job.model.removesuffix("_untrained")
    if learned:
        if variant in RQ2_AUTOENCODERS:
            result = fit_autoencoder(representative, variant, settings, untrained=job.untrained)
        elif variant in RQ1_VARIANTS:
            result = fit_rq1(representative, variant, settings, untrained=job.untrained)
        elif variant in FORECAST_VARIANTS:
            result = fit_forecast(representative, variant, settings, untrained=job.untrained)
        else:
            result = fit(representative, job.base, settings, untrained=job.untrained, measure_initial=True)
        fit_meta = {key: val for key, val in vars(result).items() if key != "model"}
        fit_meta["device"] = settings.device
    else:
        fit_meta = dict(best_epoch=None, train_windows=0, val_windows=0, seconds=0, device="cpu")
    for part in job.parts:
        path = fragment_path(job, part)
        part_meta = part_metadata(job, part)
        if not job.fit_only:
            frames = []
            for member in part.members:
                series = cached_series(member.path, member.sha256)
                if variant in RQ2_AUTOENCODERS:
                    raw = score_autoencoder(result.model, series, variant, settings)
                elif variant in RQ1_VARIANTS:
                    raw = score_rq1(result.model, series, variant, settings)
                elif variant in FORECAST_VARIANTS:
                    raw = score_forecast(result.model, series, variant, settings)
                elif variant == CALENDAR_SEGMENT_STATISTICS:
                    raw = score_calendar_segment_statistics(series, settings.window)
                else:
                    raw = (learned_scores(result.model, series, job.base, settings)
                           if learned else baseline_scores(job.base, series, settings.window))
                frames.append(pd.DataFrame({"series_id": member.series_id, "timestamp": series.timestamps, "raw": raw}))
            frame = pd.concat(frames, ignore_index=True)
            atomic_write(path, lambda tmp: frame.to_parquet(tmp, index=False))
        meta = {**part_meta, **fit_meta, "signature": signature(part_meta)}
        write_json(path.with_suffix(".json"), meta)
    return fit_meta["seconds"], perf_counter() - start


def publish(path, fragments, expected, fit_only):
    ordered = sorted(fragments, key=lambda job_part: job_part[0].group)
    group_paths = [fragment_path(job, part) for job, part in ordered]
    if not all(complete(p, p.stem, fit_only=fit_only) for p in group_paths):
        return False
    lock = path.parent / ".locks" / path.stem
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        saved = read_sidecar(path, fit_only)
        if expected_groups_present(saved, expected):
            return True
        metadata = [json.loads(p.with_suffix(".json").read_text()) for p in group_paths]
        group_names = {group["fit_group"] for group in metadata}
        fresh_members = {member for group in metadata for member in group["members"]}
        previous = [] if saved is None else saved.get("groups", [])
        retained = [group for group in previous if group["settings"] == metadata[0]["settings"] and
                    group["base_model"] == metadata[0]["base_model"] and group["fit_group"] not in group_names and
                    group.get("algorithm") == metadata[0].get("algorithm") and
                    group.get("training_schedule") == metadata[0].get("training_schedule") and
                    fresh_members.isdisjoint(group["members"])]
        sidecar = path.with_suffix(".json")
        if not fit_only:
            frames = [pd.read_parquet(p) for p in group_paths]
            if retained:
                earlier = pd.read_parquet(path)
                earlier_members = {member for group in retained for member in group["members"]}
                frames.append(earlier[earlier.series_id.isin(earlier_members)])
            frame = pd.concat(frames, ignore_index=True).sort_values(["series_id", "timestamp"], ignore_index=True)
            sidecar.unlink(missing_ok=True)
            atomic_write(path, lambda tmp: frame.to_parquet(tmp, index=False))
        metadata = sorted(metadata + retained, key=lambda group: group["fit_group"])
        write_json(sidecar, {"signature": signature(sorted(group["signature"] for group in metadata)),
                             "groups": metadata})
    return True


def run(config, data_root, results_root):
    jobs, cpu_count, mps_count = jobs_for(config, data_root, results_root)
    partitions = defaultdict(list)
    for job in jobs:
        for part in job.parts:
            partitions[part.output].append((job, part))
    expected_groups = {
        path: {fragment_path(job, part).stem for job, part in fragments}
        for path, fragments in partitions.items()
    }
    ready = {path for path, expected in expected_groups.items()
             if expected_groups_present(read_sidecar(path, partitions[path][0][0].fit_only), expected)}
    pending = defaultdict(list)
    for job in jobs:
        parts = tuple(part for part in job.parts if part.output not in ready and not
                      complete(fragment_path(job, part), signature(part_metadata(job, part)), fit_only=job.fit_only))
        if parts:
            pending[job.settings.device].append(replace(job, parts=parts))
    LOG.info("partitions=%d ready=%d pending CPU=%d MPS=%d", len(partitions), len(ready),
             len(pending["cpu"]), len(pending["mps"]))
    start = perf_counter()
    pools = {}
    failures = 0
    try:
        futures = {}
        for device, count in (("cpu", cpu_count), ("mps", mps_count)):
            if pending[device]:
                pool = pools[device] = ProcessPoolExecutor(
                    max_workers=count, mp_context=mp.get_context("spawn"), initializer=worker_init,
                )
                # Try longer windows first so a long recurrent fit does not occupy the last slot alone.
                for job in sorted(pending[device], key=lambda work: -work.settings.window):
                    futures[pool.submit(execute, job)] = job
        for task in as_completed(futures):
            job = futures[task]
            key = (f"{job.model}/{job.group}/W{job.settings.window}/seed{job.settings.seed}/"
                   f"{job.settings.device}/min{job.settings.min_best_epoch}")
            try:
                seconds, total = task.result()
                log = LOG.warning if seconds >= 60 else LOG.info
                log("%s %s fit=%.3fs task=%.3fs", "OVER_BUDGET" if seconds >= 60 else "DONE", key, seconds, total)
            except Exception:
                failures += 1
                LOG.exception("FAILED %s", key)
    finally:
        for pool in pools.values():
            pool.shutdown()
    for path, expected in sorted(expected_groups.items()):
        if path in ready:
            continue
        try:
            if not publish(path, partitions[path], expected, partitions[path][0][0].fit_only):
                LOG.error("INCOMPLETE %s", path)
                failures += 1
        except Exception:
            LOG.exception("FAILED to publish %s", path)
            failures += 1
    LOG.info("Finished in %.3fs; failure records=%d", perf_counter() - start, failures)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    config = read_config(args.config)
    log_path = args.results_root / "logs" / f"{safe_name(config['experiment'])}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)])
    return int(bool(run(config, args.data_root, args.results_root)))


if __name__ == "__main__":
    # Spawned workers in isolated mode need the canonical package for dataclass pickling.
    from src.run import main

    raise SystemExit(main())
