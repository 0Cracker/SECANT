from types import SimpleNamespace

import numpy as np
import pytest

from scripts import p3_final as p3


def test_exact_permutation_exchanges_entire_type_vectors():
    source_scores = np.array([
        [[.8, .8, .2], [.7, .7, .4]],
        [[.4, .6, .8], [.3, .6, .5]],
    ])
    # The observed minimum-of-means difference is +.05. Each partial swap
    # increases its absolute magnitude to .20, so all four are at least as extreme.
    assert p3.permutation(source_scores) == (1.0, 4)


def test_monte_carlo_includes_observed_allocation():
    source_scores = np.ones((23, 2, 1))
    source_scores[:, 1] = 0
    assert p3.permutation(source_scores) == (1 / 10001, 10000)


def test_empty_pair_lacks_p_and_ci_and_holm_preserves_input_order():
    result = p3.estimate(np.empty((0, 2, 3)), test=True)
    assert result["value"] is None
    assert result["p"] is None
    assert result["ci95"] == [None, None]
    assert p3.holm([.02, .01, .011, None, .9]) == pytest.approx([.04, .04, .04, None, .9])


@pytest.mark.parametrize(("ci", "p", "difference", "text"), [
    ([None, None], None, None, "판정 보류"),
    ([0, .2], .01, .1, "차이 없음"),
    ([-.2, -.1], .0501, -.15, "Holm 보정 후 차이 확인 안 됨"),
    ([.1, .2], .05, .15, "후보가 높음"),
    ([-.2, -.1], .05, -.15, "후보가 낮음"),
])
def test_preregistered_decision_order(ci, p, difference, text):
    assert p3.decision(dict(ci95=ci, holm_p=p, difference=difference)) == text


def test_primary_ap_pairs_points_within_each_seed_before_scoring():
    labels = np.array([0, 1, 0, 1])
    series = SimpleNamespace(splits=np.array(["val", "test", "test", "test"]), labels=labels)
    data = p3.Data(p3.DEV, {"a": ({"source": "source"}, series)}, {}, {"a": "level_shift"},
                   {"a": labels}, {
                       ("a", "moving_average", 0): (1, np.array([0, .3, .4, .5])),
                       ("a", "lstm", 0): (1, np.array([0, np.nan, .3, .4])),
                       ("a", "lstm", 1): (1, np.array([0, .3, .4, np.nan])),
                       ("a", "lstm", 2): (1, np.array([0, np.nan, .4, np.nan])),
                   })
    row = p3.pair_estimate(data, ("lstm", "moving_average"), 2, test=True)
    assert row["reference"] == pytest.approx(.75)
    assert row["value"] == pytest.approx(.75)
    assert row["common_points"] == 5
    assert row["positive_points"] == 2
    assert row["no_positive_series_seed"] == 1
    assert row["ci95"] == [None, None]


def test_nab_uses_markers_outside_official_windows_for_primary_ap():
    series = SimpleNamespace(splits=np.array(["val", "test", "test", "test"]),
                             labels=np.array([0, 1, 1, 0]))
    markers = np.array([0, 0, 0, 1])
    data = p3.Data(p3.NAB, {"a": ({}, series)}, {}, {}, {"a": markers}, {
        ("a", "moving_average", 0): (1, np.array([0, .3, .4, .5])),
    })
    assert p3.pair_estimate(data, ("moving_average",), None)["value"] == 1
    assert p3.pair_estimate(data, ("moving_average",), None, official=True)["value"] == pytest.approx(7 / 12)
