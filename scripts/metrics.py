"""Evaluate anomaly scores on one aligned, chronological test series."""

import argparse
import json
import runpy
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score


def evaluate(labels, scores, *, threshold, vus_window=100, vus_thresholds=250):
    """Use higher scores for anomalies and a caller-supplied alert threshold.

    PR-AUC uses average precision, as in TAB and TSB-AD. Events are contiguous
    runs of positive labels. Undefined metrics return NaN.
    """
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape or not labels.size:
        raise ValueError("labels and scores must be aligned nonempty 1-D arrays")
    if not np.isin(labels, (0, 1)).all() or not np.isfinite(scores).all():
        raise ValueError("labels must be binary and scores finite")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if not isinstance(vus_window, (int, np.integer)) or vus_window < 0:
        raise ValueError("vus_window must be a nonnegative integer")
    if not isinstance(vus_thresholds, (int, np.integer)) or vus_thresholds < 2:
        raise ValueError("vus_thresholds must be an integer of at least 2")

    labels = labels.astype(int)
    alerts = scores >= threshold
    starts = np.flatnonzero(np.diff(labels, prepend=0) == 1)
    stops = np.flatnonzero(np.diff(labels, append=0) == -1) + 1
    normal = labels == 0
    event_hits = [alerts[start:stop].any() for start, stop in zip(starts, stops)]
    vus_pr = float("nan")
    if len(starts) and normal.any():
        # The authors' public implementation. Avoid its unrelated oracle F1s.
        from vus.metrics import get_metrics

        vus_pr = float(get_metrics(
            scores, labels, metric="vus", version="opt",
            slidingWindow=vus_window, thre=vus_thresholds,
        )["VUS_PR"])

    return {
        "VUS-PR": vus_pr,
        "PR-AUC": float(average_precision_score(labels, scores)) if len(starts) else float("nan"),
        "Event Recall": float(np.mean(event_hits)) if event_hits else float("nan"),
        "FPR": float(np.mean(alerts[normal])) if normal.any() else float("nan"),
    }


def test_metrics():
    """Check event counting, undefined denominators and the official VUS API."""
    from vus.metrics import get_metrics

    labels = np.array([0, 1, 1, 0, 0, 1, 0, 0])
    scores = np.array([0.2, 0.9, 0.3, 0.8, 0.4, 0.1, 0.7, 0.0])
    partial = evaluate(labels, scores, threshold=0.8, vus_window=2)
    assert partial["Event Recall"] == 0.5
    assert partial["FPR"] == 0.2  # Exact ties to the threshold count as alerts.
    assert np.isclose(partial["PR-AUC"], (1 + 2 / 5 + 3 / 7) / 3)
    official = get_metrics(scores, labels, metric="vus", slidingWindow=2)["VUS_PR"]
    assert 0 <= partial["VUS-PR"] <= 1
    assert np.isclose(partial["VUS-PR"], official)

    perfect = evaluate(labels, labels, threshold=0.5, vus_window=2)
    assert all(np.isclose(perfect[key], value) for key, value in {
        "VUS-PR": 1, "PR-AUC": 1, "Event Recall": 1, "FPR": 0,
    }.items())

    all_normal = evaluate([0, 0], [0.25, 0.75], threshold=0.5)
    assert all(np.isnan(all_normal[key]) for key in ("VUS-PR", "PR-AUC", "Event Recall"))
    assert all_normal["FPR"] == 0.5
    all_anomalous = evaluate([1, 1], [0.25, 0.75], threshold=0.5)
    assert np.isnan(all_anomalous["FPR"]) and np.isnan(all_anomalous["VUS-PR"])
    assert all_anomalous["PR-AUC"] == all_anomalous["Event Recall"] == 1.0

    try:
        evaluate([0, 2], [0.1, 0.2], threshold=0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("nonbinary labels must fail validation")

    print(f"vus=={version('vus')}; scikit-learn=={version('scikit-learn')}")
    print("partial", json.dumps(partial))
    print("perfect", json.dumps(perfect))
    print("PASS: partial hit, perfect ranking, single-class inputs, invalid labels")


def test_legacy_vus():
    """Check the read-only legacy port against the installed authors' package."""
    from vus.metrics import get_metrics

    path = Path(__file__).resolve().parents[1] / "legacy" / "code" / "src" / "vus.py"
    legacy = runpy.run_path(str(path))["range_auc_volume"]
    rng = np.random.default_rng(20261209)
    cases = [("partial", np.array([0, 1, 1, 0, 0, 1, 0, 0]),
              np.array([0.2, 0.9, 0.3, 0.8, 0.4, 0.1, 0.7, 0.0]))]
    for name, intervals in (
        ("disjoint", [(23, 25), (99, 126)]),
        ("edges", [(0, 3), (210, 256)]),
        ("nearby", [(40, 55), (57, 70)]),
    ):
        labels = np.zeros(256, dtype=int)
        for start, stop in intervals:
            labels[start:stop] = 1
        cases.append((name, labels, rng.random(len(labels))))
    labels = np.zeros(256, dtype=int)
    labels[40:60] = labels[150] = 1
    cases.extend((
        ("ties", labels, rng.integers(0, 4, size=len(labels)).astype(float)),
        ("constant", labels, np.ones(len(labels))),
        ("perfect", labels, labels.astype(float)),
    ))
    differences = []
    for name, labels, scores in cases:
        errors = []
        for window in (0, 2, 24, 100):
            official = get_metrics(scores, labels, metric="vus", version="opt",
                                   slidingWindow=window, thre=250)["VUS_PR"]
            _, port = legacy(labels, scores, window_size=window, thre=250)
            np.testing.assert_allclose(port, official, rtol=0, atol=1e-12)
            errors.append(abs(port - official))
        print(f"legacy {name}: max absolute difference={max(errors):.12g}")
        differences.extend(errors)
    print(f"PASS: {len(differences)} legacy comparisons; max absolute difference={max(differences):.12g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-legacy", action="store_true", help="compare with the legacy VUS port")
    args = parser.parse_args()
    test_metrics()
    if args.compare_legacy:
        test_legacy_vus()
