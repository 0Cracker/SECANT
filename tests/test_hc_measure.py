import json
import subprocess
import sys

import pandas as pd
import pytest

from scripts import hc_measure as hc
from scripts import inject_v3, select_sources_v3


def frame(scores):
    point = pd.DataFrame(scores, columns=["source", "seed", "key", "PR-AUC", "series_id"])
    return (point.assign(events=1, FPR=.01, FPR_echo_7d=.02), 0)


def test_paired_learning_gain_is_difference_of_population_estimates():
    scores = {"moving_average": (.8, .1), "persistence": (.2, .6), "segment_statistics": (.4, .4),
              "calendar_median": (.3, .3), "lstm": (.7, .8), "lstm_untrained": (.6, .5)}
    frames = {name: frame([(source, 0, "local_spike:2", value, source)
                           for source, value in zip(("a", "b"), values)])
              for name, values in scores.items()}
    report = hc.report(frames, 0, {}, "synth_dev2", "lstm", 1, (0,))
    assert report["pr_auc"]["value"] == pytest.approx(.75)
    assert report["untrained"]["pr_auc"] == pytest.approx(.55)
    assert report["best_no_training_baseline"] == {"model": "moving_average", "pr_auc": .45}
    assert report["learning_gain"]["value"] == pytest.approx(.20)
    assert report["learning_gain"]["ci95"] == pytest.approx([-.10, .20])
    assert report["learning_gain"]["bootstrap_draws"] == 1000
    assert report["per_seed"][0]["learning_gain"] == pytest.approx(.20)
    assert report["guards"]["FPR_echo_7d"] == {"value": .02, "sources": 2}


def test_rq4_takes_lowest_type_after_averaging_sources():
    rows = [("a", 0, "local_spike:2", .2, "a_point"), ("a", 0, "level_shift", .8, "a_level"),
            ("b", 0, "local_spike:2", .8, "b_point"), ("b", 0, "level_shift", .4, "b_level"),
            ("b", 0, "peak_missing", .7, "b_context")]
    frames = {model: frame(rows) for model in hc.BASELINES}
    report = hc.report(frames, 0, {}, "synth_dev2", "persistence", 4, (0,))
    assert report["by_type_pr_auc"] == pytest.approx(dict(Point=.5, Collective=.6, Contextual=.7))
    assert report["pr_auc"]["value"] == pytest.approx(.5)
    assert report["pr_auc"]["bootstrap_draws"] == 1000
    assert report["learning_gain"]["value"] == 0
    assert report["counts"]["target_events"] == 5


def test_eval_is_refused_before_model_execution(monkeypatch):
    monkeypatch.delenv("SECANT_OPEN_EVAL", raising=False)
    result = subprocess.run(
        [sys.executable, "-I", "-B", str(hc.ROOT / "scripts/hc_measure.py"),
         "--rq", "1", "--model", "persistence", "--dataset", "synth_eval2"],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "SECANT_OPEN_EVAL=1" in result.stderr
    monkeypatch.setenv("SECANT_OPEN_EVAL", "1")
    hc.require_access("synth_eval2")


def test_v31_source_split_and_eval_lock():
    saved = json.loads(select_sources_v3.SPLIT.read_text())
    assert json.loads(json.dumps(select_sources_v3.select())) == saved
    dev = {row["source"] for row in saved["sources"] if row["pool"] == "dev"}
    evaluation = {row["source"] for row in saved["sources"] if row["pool"] == "eval"}
    assert dev.isdisjoint(evaluation)
    assert set().union(*select_sources_v3.LEGACY.values()) <= dev
    assert saved["counts"]["eval"] == {"strong_daily": 7, "weak_cpu": 2}
    folder = hc.DATA_ROOT / "synth_eval2"
    lock = json.loads((folder / "LOCK.json").read_text())
    assert lock["artifacts"] == inject_v3.hashes(folder)
    assert lock["inputs"] == {str(path.relative_to(hc.ROOT)): inject_v3.digest(path)
                              for path in inject_v3.LOCK_INPUTS}
    manifest = json.loads((folder / "manifest.json").read_text())
    assert set(manifest["sources"]) == evaluation
    assert manifest["seed"] != json.loads((hc.DATA_ROOT / "synth_dev2/manifest.json").read_text())["seed"]
