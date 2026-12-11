"""Compare detector combinations and alert policies on the same scored cases."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

METRICS = ["ap", "fpr", "event_recall", "first_sample_recall", "false_starts_per_day"]
SOURCE_KEYS = ["type", "policy", "model", "source", "seed", "key"]
POLICIES = ["test_normal_5pct", "validation_5pct"]


def cutoff(normals):
    # Strictly exceed the boundary so ties cannot exhaust more than the budget.
    boundary = np.sort(normals)[-1 - int(np.floor(0.05 * len(normals)))]
    return np.nextafter(boundary, np.inf)


def summarize(rows, output):
    cases = pd.DataFrame(rows)
    settings = cases.groupby(SOURCE_KEYS)[METRICS].mean()
    source = (
        settings.groupby(level=SOURCE_KEYS[:-1])
        .mean()
        .groupby(level=SOURCE_KEYS[:-2])
        .mean()
    )
    source.to_csv(output / "by_source.csv")
    source.groupby(level=["type", "policy", "model"]).mean().to_csv(
        output / "summary.csv"
    )
    subtypes = settings.groupby(
        level=["type", "policy", "model", "key", "source"]
    ).mean()
    subtypes.groupby(level=["type", "policy", "model", "key"]).mean().to_csv(
        output / "subtypes.csv"
    )
    comparisons = [
        ("Hybrid", "Learned pair"),
        ("Hybrid", "Calendar"),
        ("Hybrid", "STL"),
        ("Hybrid", "Stats"),
        ("Hybrid", "Statistical trio"),
        ("Hybrid", "Random pair + stats"),
        ("Forecast + stats", "Random forecast + stats"),
        ("Calendar + stats", "Random calendar + stats"),
        ("Hybrid", "Forecast + stats"),
        ("Hybrid", "Calendar + stats"),
        ("Forecast + stats", "Stats"),
        ("Calendar + stats", "Stats"),
    ]
    rows = []
    for (kind, policy), group in source.groupby(level=["type", "policy"]):
        for candidate, baseline in comparisons:
            a = group.xs(candidate, level="model")
            b = group.xs(baseline, level="model").reindex(a.index)
            delta = (a - b).to_numpy()
            assert np.isfinite(delta).all()
            n = len(delta)
            rng = np.random.default_rng(0)
            boot = delta[rng.integers(n, size=(10000, n))].mean(axis=1)
            lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
            for j, metric in enumerate(METRICS):
                rows.append(
                    {
                        "type": kind,
                        "policy": policy,
                        "candidate": candidate,
                        "baseline": baseline,
                        "metric": metric,
                        "sources": n,
                        "wins": int((delta[:, j] > 1e-12).sum()),
                        "difference": delta[:, j].mean(),
                        "low": lo[j],
                        "high": hi[j],
                    }
                )
    pd.DataFrame(rows).to_csv(output / "paired.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with np.load(args.scores, allow_pickle=False) as archive:
        models = archive["models"].tolist()
        index = json.loads(str(archive["index"]))
        for case in index:
            scores = archive[case["id"]]
            labels = archive[case["id"] + "_y"].astype(bool)
            normal = ~labels
            events = case["events"]
            starts = np.asarray([start for start, _ in events])
            days = len(labels) * case["interval_minutes"] / 1440
            for j, model in enumerate(models):
                values = scores[:, j]
                ap = average_precision_score(labels, values)
                thresholds = (cutoff(values[normal]), case["validation_5pct"][j])
                for policy, threshold in zip(POLICIES, thresholds):
                    alerts = values >= threshold
                    fpr = alerts[normal].mean()
                    if policy == POLICIES[0]:
                        assert fpr <= 0.05
                    new_alerts = alerts & ~np.r_[False, alerts[:-1]]
                    rows.append(
                        {
                            "type": case["type"],
                            "source": case["source"],
                            "key": case["key"],
                            "seed": case["seed"],
                            "model": model,
                            "policy": policy,
                            "ap": ap,
                            "fpr": fpr,
                            "event_recall": np.mean(
                                [alerts[a:b].any() for a, b in events]
                            ),
                            "first_sample_recall": alerts[starts].mean(),
                            "false_starts_per_day": (new_alerts & normal).sum() / days,
                        }
                    )
    summarize(rows, args.output)
    print(f"Evaluated {len(index)} series-seed cases and {len(models)} detectors.")


if __name__ == "__main__":
    main()
