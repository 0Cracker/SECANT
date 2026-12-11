import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from scripts.evaluate import aggregate_for_interval, alert_regions, evaluate_config, select_windows, W_TARGETS
from src.data import prepare_series
from src.models import BASELINES, LEARNED_MODELS
from src.run import CONTEXT_VARIANTS, candidate_windows, jobs_for, window_steps
from src.scoring import aggregate_scores, evaluate_scores, fit_thresholds, threshold_points
from test_detectors import contract


ROOT = Path(__file__).resolve().parents[1]


def test_threshold_excludes_only_val_anomaly_and_24_following_points():
    series = prepare_series(contract(np.arange(170), 30, 107, anomalies=(29, 31, 120)))
    scores = pd.DataFrame({"point": np.arange(170, dtype=float), "sparse": np.arange(170, dtype=float)})
    scores.loc[32:55] = 1e6
    scores.loc[[56, 57, 58], "sparse"] = np.nan
    eligible = threshold_points(scores, series, 24)
    assert eligible["point"].count() == 52
    assert eligible["sparse"].count() == 49
    assert list(eligible.index) == [30, *range(56, 107)]
    thresholds = fit_thresholds(scores, series)
    assert thresholds == {"point": pytest.approx(np.quantile([30, *range(56, 107)], .99)), "sparse": None}
    report = evaluate_scores(scores, series, thresholds, vus_window=2)["sparse"]
    assert np.isfinite(report["PR-AUC"])
    assert np.isfinite(report["VUS-PR"])
    assert np.isnan(report["Event Recall"]) and np.isnan(report["FPR"])


def make_dataset(path, mutate_after=None):
    folder = path / "synth_fixture"
    (folder / "series").mkdir(parents=True)
    series_entries = []
    events = []
    for index, sid in enumerate(("a", "b")):
        t = np.arange(290)
        anomaly_positions = (207, 211)
        frame = contract(np.sin(t / 7), 90, 180, anomaly_positions)
        frame.loc[211, ["anomaly_type", "subtype"]] = ["Contextual", "peak_missing"]
        if mutate_after is not None and sid == "b":
            frame.loc[mutate_after:, "value"] += 100
        frame.to_csv(folder / "series" / f"{sid}.csv", index=False)
        series_entries.append(dict(series_id=sid, fit_group="s", source="s", interval_minutes=60))
        for position in anomaly_positions:
            kind, subtype = frame.loc[position, ["anomaly_type", "subtype"]]
            events.append(dict(series_id=sid, event_id=position + 1, start=position, stop=position + 1,
                               anomaly_type=kind, subtype=subtype))
    (folder / "manifest.json").write_text(json.dumps({"series": series_entries}))
    pd.DataFrame(events).to_csv(folder / "events.csv", index=False)
    return folder


def test_alert_region_priority_and_nominal_clock():
    series = prepare_series(contract(np.arange(300), 50, 100, anomalies=(110, 279)))
    events = [type("Event", (), {"start": t, "stop": t + 1}) for t in (110, 279)]
    regions = alert_regions(series, events, 24)
    assert np.flatnonzero(regions["echo_1d"]).tolist() == [135, 136]
    assert np.flatnonzero(regions["echo_7d"]).tolist() == [276, 277, 278]
    assert not regions["echo"][279:281].any()
    assert np.all(np.sum([regions[k] for k in ("post", "echo", "elsewhere")], axis=0) == (series.labels == 0))


def test_fits_group_bytes_and_causal_scores_through_runner(tmp_path):
    model_names = [*BASELINES, *LEARNED_MODELS, *CONTEXT_VARIANTS]
    models = [{"id": m, "horizons": ["2h", "12h"]} if m.endswith("_ae") else m for m in model_names]
    config = dict(experiment="integration", models=models, datasets=["synth_fixture"],
                  horizons=["2h"], seeds=[0], untrained=True, devices={"mps_workers": 0, "cpu_workers": 2},
                  training={"epochs": 2, "hidden": 8},
                  evaluation={"workers": 1, "vus_window": 2, "aggregation": {"sensitivity_horizons": ["12h"]}})
    path = tmp_path / "fixture.yaml"
    path.write_text(yaml.safe_dump(config))
    score_root = tmp_path / "before"
    original_dir, changed_dir = tmp_path / "data", tmp_path / "changed"
    make_dataset(original_dir)
    changed = make_dataset(changed_dir, mutate_after=220)

    def run(input_root, output, check=True):
        return subprocess.run(
            [sys.executable, "-I", "-B", str(ROOT / "src/run.py"), str(path),
             "--data-root", str(input_root), "--results-root", str(output)],
            capture_output=True, text=True, check=check,
        )

    run(original_dir, score_root)
    run(changed_dir, tmp_path / "after")
    files = sorted((score_root / "scores").glob("*/*/w*/seed0.parquet"))
    assert len(files) == len(model_names) + len(LEARNED_MODELS) + len(CONTEXT_VARIANTS)
    for before_path in files:
        relative = before_path.relative_to(score_root)
        group_metadata = json.loads(before_path.with_suffix(".json").read_text())["groups"]
        assert len(group_metadata) == 1 and set(group_metadata[0]["members"]) == {"a", "b"}
        before, after = pd.read_parquet(before_path), pd.read_parquet(tmp_path / "after" / relative)
        assert list(before) == ["series_id", "timestamp", "raw"]
        before, after = (frame.loc[frame["series_id"] == "b", "raw"].to_numpy() for frame in (before, after))
        np.testing.assert_array_equal(before[:220], after[:220])
        before_aggregated, _ = aggregate_for_interval(before, config["evaluation"], 60)
        after_aggregated, _ = aggregate_for_interval(after, config["evaluation"], 60)
        np.testing.assert_array_equal(before_aggregated.iloc[:220], after_aggregated.iloc[:220])
        assert not np.array_equal(before[220:], after[220:])
    hashes = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert "pending CPU=0 MPS=0" in run(original_dir, score_root).stderr
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == expected for p, expected in hashes.items())

    evaluate_config(config, original_dir, score_root)
    tables = score_root / "tables" / config["experiment"]
    rows = pd.read_csv(tables / "per_series.csv")
    overall = rows[(rows.scope == "overall") & (rows.model == "persistence")]
    typed = rows[(rows.scope == "type:Point") & (rows.model == "persistence")]
    assert overall.events.eq(2).all() and typed.events.eq(1).all()
    assert rows[rows.aggregation.eq("window_mean")].aggregation_window.eq(4).all()
    assert rows[rows.aggregation.eq("window_mean_12h")].aggregation_window.eq(12).all()
    assert set(rows[rows.model.eq("mlp_ae")].horizon) == {"12h"}
    assert pd.read_csv(tables / "event_detection_matrix.csv").shape[0] == 4
    curve = pd.read_csv(score_root / "curves" / "integration_event_scores.csv")
    assert curve.offset.min() == -10 and curve.offset.max() == 48

    # A CSV formatting change leaves parsed observations equal but invalidates the fit group.
    altered = changed / "series" / "b.csv"
    payload = altered.read_bytes()
    prefix, marker, tail = payload.partition(b",train\n")
    assert marker
    altered.write_bytes(prefix + b",\"train\"\n" + tail)
    jobs, _, _ = jobs_for(config, changed_dir, tmp_path / "invalid")
    assert all("train/val bytes" in job.issue for job in jobs)
    bad = run(changed_dir, tmp_path / "invalid", check=False)
    assert bad.returncode and "train/val bytes or interval differ" in bad.stderr


@pytest.mark.parametrize(("interval", "expected"), [
    (1, (96, 96, 96)), (5, (24, 96, 96)), (30, (4, 24, 48)), (60, (2, 12, 24)),
])
def test_hour_horizons(interval, expected):
    assert tuple(window_steps(h, interval) for h in ("2h", "12h", "24h")) == expected


@pytest.mark.parametrize(("interval", "main", "sensitivity"), [(1, 96, 96), (5, 24, 96), (30, 4, 24), (60, 4, 12)])
def test_aggregation_window_is_fixed_per_interval(interval, main, sensitivity):
    raw = np.arange(120, dtype=float)
    scores, windows = aggregate_for_interval(raw, {"aggregation": {"sensitivity_horizons": ["12h"]}}, interval)
    assert windows == dict(point=1, window_mean=main, window_mean_12h=sensitivity, ewma=main, ewma_12h=sensitivity)
    assert scores.window_mean.iloc[-1] == raw[-main:].mean()
    np.testing.assert_array_equal(scores.ewma_12h, aggregate_scores(raw, sensitivity).ewma)


def test_reconstruction_candidates_and_point_only_inclusive_tie(tmp_path):
    folder = tmp_path / "synth_dev"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({"series": {"a": {"interval_minutes": 60}}}))
    assert candidate_windows(["2h", "12h", "24h"], 60, 8) == {"12h": 12, "24h": 24}
    assert candidate_windows(["12h"], 60, 12) == {}
    rows = []
    for horizon, scores in (("2h", (1, 1, 1)), ("12h", (0.25, 0.25, 0.25)), ("24h", (0.25, 0.5, 0.75))):
        for seed, score in enumerate(scores):
            for scope in W_TARGETS:
                for aggregation, value in (("point", score), ("window_mean", float(horizon == "24h"))):
                    rows.append({"dataset": "synth_dev", "model": "mlp_ae", "horizon": horizon, "seed": seed,
                                 "scope": scope, "aggregation": aggregation, "source": "a", "PR-AUC": value})
    selection, seeds = select_windows(pd.DataFrame(rows), {"models": ["mlp_ae"]}, tmp_path)
    assert selection.set_index("horizon").at["2h", "status"] == "invalid_compression"
    assert selection[selection.selected].horizon.tolist() == ["12h"]
    assert seeds[seeds.horizon.eq("24h")]["mean"].tolist() == [0.25, 0.5, 0.75]
