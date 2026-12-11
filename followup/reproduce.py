"""Regenerate the portable follow-up analyses and compare the tables to the report snapshot."""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
# These two tables are replayed from the original P3 scores by check_primary.py.
P3_TABLES = {"primary_replay.csv", "real_controls.csv"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Directory for regenerated CSVs and figures"
    )
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    args = parser.parse_args()
    out = args.output.resolve()
    inputs = args.inputs.resolve()
    if out in (HERE / "results", inputs):
        parser.error(
            "Choose an output directory separate from the inputs and reference results."
        )
    for script, source in [
        ("analyze.py", inputs / "scores.npz"),
        ("compare_detectors.py", inputs / "scores.npz"),
        ("summarize_probes.py", inputs),
    ]:
        subprocess.run([sys.executable, "-B", HERE / script, source, out], check=True)
    reference = HERE / "results"
    for table in sorted(reference.glob("*.csv")):
        if table.name in P3_TABLES:
            continue
        expected = pd.read_csv(table)
        actual = pd.read_csv(out / table.name)
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-10, atol=1e-12)
    print(f"Verified report tables; regenerated figures and CSVs in {out}")


if __name__ == "__main__":
    main()
