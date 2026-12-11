"""Run the same cloud KPI protocol on the official AIOps finals CSV."""

from pathlib import Path
from runpy import run_path
from zipfile import ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = "aiops_kpi"


def read_aiops():
    with ZipFile(ROOT / "data" / DATASET / "phase2_train.csv.zip") as archive:
        with archive.open("phase2_train.csv") as member:
            rows = pd.read_csv(member, dtype={"timestamp": "int64", "label": "int8", "KPI ID": "category"})
    for kpi, frame in rows.groupby("KPI ID", observed=True, sort=True):
        yield str(kpi), "finals_train_csv", frame


if __name__ == "__main__":
    # The isolated interpreter does not add the scripts directory to sys.path.
    cloud_eda = run_path(str(Path(__file__).with_name("eda_microsoft_cloud.py")))
    cloud_eda["analyze"](DATASET, read_aiops())
