import numpy as np
import pytest

from scripts import fusion_v3_headroom as headroom


def test_budget_cutoff_keeps_boundary_ties_out_of_an_exceeded_budget():
    scores = np.r_[np.zeros(97), 2., 5., 5.]
    cutoff = headroom.budget_cutoff(scores, .02)
    assert (scores >= cutoff).sum() == 2
    cutoff = headroom.budget_cutoff(scores, .01)
    assert (scores >= cutoff).sum() == 0


def test_event_pair_counts_allow_members_to_detect_at_different_points():
    alerts = np.array([[True, False], [False, True], [True, False], [False, True], [False, False]])
    events = (slice(0, 2), slice(2, 3), slice(3, 4), slice(4, 5))
    hits = headroom.event_hits(alerts, events)
    stats = headroom.contingency(hits[:, 0], hits[:, 1])
    assert [stats[key] for key in ("a_only", "b_only", "both", "neither")] == [1, 1, 1, 1]
    assert stats["union_recall"] == .75


def test_percentile_against_normals_uses_half_weight_for_tied_scores():
    actual = headroom.percentile_against_reference(np.array([1, 2, 3, 5]), np.array([1, 1, 2, 4]))
    assert actual == pytest.approx([.25, .625, .75, 1])


def test_precision_at_positive_thresholds_reconstructs_average_precision_with_ties():
    scores = np.array([.4, .3, .3, .2, .1, .6])
    labels = np.array([True, False, True, False, True, False])
    precision = headroom.precision_at_positives(scores, labels)
    assert precision == pytest.approx([.5, .5, .5])
    assert precision.mean() == pytest.approx(headroom.average_precision_score(labels, scores))


def test_per_model_budget_and_matched_union_budget_are_distinct():
    cases = []
    for kind in headroom.SCOPES[1:]:
        normal = np.r_[np.ones(100, dtype=bool), False]
        scores = np.zeros((len(normal), len(headroom.MODELS)))
        for i in range(scores.shape[1]):
            scores[i, i] = scores[-1, i] = 3 + i
        cases.append(headroom.Case(kind, kind, 0, kind, kind, normal, (slice(100, 101),),
                                   scores, scores, scores > 0, scores))
    rows, _, _ = headroom.measure_seed(cases, 0)
    overall = {(row["regime"], row["composition"]): row for row in rows if row["scope"] == "overall"}
    each = overall["one_percent_each", "mixed"]
    matched = overall["one_percent_matched", "mixed"]
    assert each["union"]["false_alerts"] == 12
    assert matched["union"]["false_alerts"] == 3
    assert matched["normal_points"] == 300
    assert matched["union"]["detected"] == 3
