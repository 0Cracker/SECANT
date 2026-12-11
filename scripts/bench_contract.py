"""Verify supported windows on the generated contract data without editing it."""

import argparse
import csv
import sys
from dataclasses import replace
from itertools import groupby
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_compute import BUDGET, LEARNED_MODELS, ROOT, worker_init
from src.data import load_series, window_ends
from src.train import fit


def normal_counts(series, window):
    return {
        split: len(window_ends(series, window, reconstruction=False, fit_split=split))
        for split in ("train", "val")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "eda" / "bench_compute")
    parser.add_argument("--contract", type=Path, default=ROOT / "data" / "eval")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    worker_init(1)
    fields = ("dataset", "series", "rows", "val_anomalies", "longest_normal_val", "train_w48",
              "val_w48", "train_w16", "val_w16", "error")
    timing_fields = ("dataset", "series", "model", "window", "seconds", "train_windows",
                     "val_windows", "epochs_done", "status", "val_loss")
    with (args.output / "contract_coverage.csv").open("w", newline="") as coverage_file, (
        args.output / "contract_short_fit.csv"
    ).open("w", newline="") as timing_file:
        coverage = csv.DictWriter(coverage_file, fieldnames=fields)
        timing = csv.DictWriter(timing_file, fieldnames=timing_fields)
        coverage.writeheader()
        timing.writeheader()
        for path in sorted(args.contract.glob("*/series/*.csv")):
            ids = {"dataset": path.parents[1].name, "series": path.stem}
            try:
                series = load_series(path)
            except ValueError as error:
                coverage.writerow({**ids, "error": str(error)})
                continue
            baseline = normal_counts(series, BUDGET.window)
            short = normal_counts(series, 16)
            labels = series.labels[series.splits == "val"]
            longest = max((len(list(run)) for label, run in groupby(labels) if label == 0), default=0)
            coverage.writerow({
                **ids, "rows": len(series.values), "val_anomalies": int(labels.sum()),
                "longest_normal_val": longest,
                **{f"{split}_w48": count for split, count in baseline.items()},
                **{f"{split}_w16": count for split, count in short.items()},
            })
            if not min(baseline.values()) and min(short.values()):
                for model in LEARNED_MODELS:
                    result = fit(series, model, replace(BUDGET, window=16))
                    timing.writerow({
                        **ids, "model": model, "window": 16, "seconds": result.seconds,
                        "val_loss": result.best_validation["val_loss"], "train_windows": result.train_windows,
                        "val_windows": result.val_windows, "epochs_done": len(result.history),
                        "status": result.stop_reason,
                    })


if __name__ == "__main__":
    main()
