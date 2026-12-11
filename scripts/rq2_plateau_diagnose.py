"""Measure the RQ2 calibration ablations and statistical control on synth_dev2."""

import argparse
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import hc_measure as hc
from src.rq2_models import CALENDAR_SEGMENT_STATISTICS
from src.run import write_json

DATASET = "synth_dev2"
MODELS = ("ae_calcenter", "ae_calscale", CALENDAR_SEGMENT_STATISTICS)


def amplitude_pr_auc(point):
    selected = point.loc[point.key.eq("amplitude_reduction")]
    values = selected.groupby(["source", "seed"])["PR-AUC"].mean()
    if values.empty or values.isna().any():
        raise ValueError("missing amplitude reduction PR-AUC")
    return dict(value=float(values.mean()), sources=selected.source.nunique(), source_seed_cells=len(values))


def diagnose(output):
    with tempfile.TemporaryDirectory(prefix="secant-rq2-diagnose-") as scratch:
        frames, errors, failures = hc.collect(DATASET, [*hc.BASELINES, *MODELS], hc.SEEDS, Path(scratch))
    for name in MODELS:
        measurement = hc.report(frames, errors, failures, DATASET, name, 2, hc.SEEDS)
        if measurement["errors"] or measurement["pr_auc"] is None:
            raise RuntimeError(f"{name}: incomplete hillclimb measurement: {measurement}")

        variants = {name: measurement["pr_auc"]["value"]}
        if (control := measurement["untrained"]) is not None:
            variants[control["model"]] = control["pr_auc"]
        diagnostics = {}
        for variant, rq2 in variants.items():
            point, missing_thresholds = frames[variant]
            if missing_thresholds:
                raise RuntimeError(f"{variant}: {missing_thresholds} missing thresholds")
            diagnostics[variant] = dict(rq2_pr_auc=rq2, amplitude_pr_auc=amplitude_pr_auc(point))

        write_json(output / name / "hc_measure.json", measurement)
        write_json(output / name / "diagnostics.json", dict(
            dataset=DATASET, model=name, rq=2, seeds=list(hc.SEEDS), variants=diagnostics,
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    diagnose(args.output)


if __name__ == "__main__":
    from scripts.rq2_plateau_diagnose import main

    main()
