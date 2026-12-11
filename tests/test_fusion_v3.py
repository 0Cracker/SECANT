import csv
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import fusion_v3 as fusion


def test_validation_upper_tail_counts_ties_and_orders_scores_beyond_max():
    raw = np.array([0.0, 2.0, 2.0, 1.0, 2.0, 2.1, 3.0, np.nan])
    normal_val = np.arange(len(raw)) < 3
    scores = fusion.neg_log_p(raw, normal_val)
    assert np.exp(-scores[3:5]) == pytest.approx([2 / 3, 2 / 3])
    assert 0 < np.exp(-scores[6]) < np.exp(-scores[5]) < 1 / 4
    assert np.isnan(scores[7])


def test_constant_validation_tail_keeps_scores_finite():
    raw = np.array([5.0, 5.0, 6.0, 7.0])
    scores = fusion.neg_log_p(raw, np.array([True, True, False, False]))
    assert scores == pytest.approx([0, 0, np.log(3) + 1, np.log(3) + 2])


def test_stack_predictions_exclude_entire_held_out_source_and_round_trip_final_fit():
    x = np.array([[0.0, 0], [2.0, 1], [3.0, 2], [1.0, 0.5], [9.0, 9.0]])
    labels = np.array([0, 1, 1, 0, 0])
    test = np.array([True, True, True, True, False])
    a = fusion.Case("a1", "a", 4, labels, test, x, x, x)
    b = replace(a, sid="a2")
    c = replace(a, sid="b1", source="b")
    d = replace(a, sid="c1", source="c")
    before, folds, final = fusion.stack_oof([a, b, c, d])
    after, _, _ = fusion.stack_oof([replace(a, labels=1 - labels), replace(b, labels=1 - labels), c, d])
    np.testing.assert_array_equal(before["a1"], after["a1"])
    np.testing.assert_array_equal(before["a2"], after["a2"])
    assert not np.allclose(before["b1"], after["b1"])
    fold = next(row for row in folds if row["held_out"] == "a")
    assert fold["train_sources"] == ["b", "c"]
    assert fold["train_points"] == fold["test_points"] == 8
    assert final["points"] == 16
    assert fusion.stack_score(x, final) == pytest.approx(x @ final["coefficients"] + final["intercept"])


def test_decision_append_preserves_other_worker_rows_and_skips_existing_w18_rows(tmp_path):
    path = tmp_path / "decision.tsv"
    fields = "id\trq\thypothesis\tchange\tbefore\tafter\tdelta\ttests\tverdict\tnote\n"
    other_worker = "rq2__ae\t2\t\t\t\t\t\t\tkeep\tW17\n"
    path.write_text(fields + other_worker)
    row = dict(id="rq4__mixed__fuse_stack", rq=4, verdict="revert")
    fusion.append_decisions(path, [row])
    fusion.append_decisions(path, [row])
    assert path.read_text().startswith(fields + other_worker)
    with path.open() as handle:
        entries = list(csv.DictReader(handle, delimiter="\t"))
    assert [entry["id"] for entry in entries] == ["rq2__ae", row["id"]]


def test_all_fusions_produce_three_seed_records_and_save_development_coefficients(tmp_path):
    series = SimpleNamespace(splits=np.array(["val", "val", "val", "test", "test", "test"]),
                             labels=np.array([0, 0, 0, 0, 1, 0]))
    inputs = {sid: ({"source": sid}, series) for sid in ("a", "b", "c")}
    scores = {}
    for sid in inputs:
        for i, model in enumerate(fusion.SINGLE_MODELS):
            seeds = [0] if model in fusion.hc.BASELINES else fusion.hc.SEEDS
            for seed in seeds:
                scores[sid, model, seed] = 4, np.array([0., 1., 2., .5, 3. + i, 1.]) + seed
    candidates = list(fusion.fusion_candidates(inputs, scores, tmp_path))
    assert len(candidates) == 18
    for _, records, _ in candidates:
        assert {(sid, seed) for sid, _, _, seed, _ in records} == {
            (sid, seed) for sid in inputs for seed in fusion.hc.SEEDS}
        assert all(np.isfinite(raw).all() for _, _, _, _, raw in records)
    cv = json.loads((tmp_path / "stack_cv.json").read_text())
    assert len(cv["folds"]) == 27
    assert all(row["held_out"] not in row["train_sources"] for row in cv["folds"])
    full = json.loads((tmp_path / "stack_coefficients.json").read_text())
    assert full["compositions"]["mixed"]["members"] == list(fusion.COMPOSITIONS["mixed"])
    assert full["compositions"]["no_training"]["seeds"]["0"] == full["compositions"]["no_training"]["seeds"]["2"]
