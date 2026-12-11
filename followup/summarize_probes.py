"""Estimate paired input effects and plot source variation and collective subtypes."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    root = args.results
    root.mkdir(parents=True, exist_ok=True)
    for prefix in ("probe", "probe_untrained"):
        cases = pd.read_csv(
            args.inputs / f"{prefix}_cases.csv", dtype={"normal_mse": "float32"}
        )
        fields = ["ap", "normal_mse"]
        source = (
            cases.groupby(["probe", "source", "seed", "key"])[fields]
            .mean()
            .groupby(level=["probe", "source", "seed"])
            .mean()
            .groupby(level=["probe", "source"])
            .mean()
        )
        source.to_csv(root / f"{prefix}_by_source.csv")
        source.groupby(level="probe").mean().to_csv(root / f"{prefix}_summary.csv")
    frames = {
        tag: pd.read_csv(root / name).pivot(
            index="source", columns="probe", values="ap"
        )
        for tag, name in [
            ("trained", "probe_by_source.csv"),
            ("initial", "probe_untrained_by_source.csv"),
        ]
    }
    trained = frames["trained"]
    frames["initial"].reindex_like(trained)
    differences = {
        name: frame.sub(frame.intact, axis=0) for name, frame in frames.items()
    }
    differences["trained_minus_initial"] = (
        differences["trained"] - differences["initial"]
    )
    probes = ["shift_clock_12h", "reverse_value_history", "mask_day_week_lags"]
    subjects = len(trained)
    indices = np.random.default_rng(0).integers(subjects, size=(10000, subjects))
    rows = []
    for tag, frame in differences.items():
        for probe in probes:
            delta = frame[probe].to_numpy()
            assert np.isfinite(delta).all()
            lo, hi = np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])
            rows.append(
                {
                    "weights": tag,
                    "probe": probe,
                    "sources": subjects,
                    "delta_ap": delta.mean(),
                    "low": lo,
                    "high": hi,
                    "sources_decreased": int((delta < 0).sum()),
                }
            )
    pd.DataFrame(rows).to_csv(root / "probe_contrasts.csv", index=False)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 3.7), layout="constrained")
    colors = ["#15556d", "#a04b30"]
    left.axvline(0, lw=1, color="#777777")
    for j, (tag, label) in enumerate(
        [("trained", "Trained"), ("initial", "Initial weights")]
    ):
        for i, probe in enumerate(probes):
            values = differences[tag][probe].sort_index()
            y = i + (j - 0.5) * 0.30
            left.scatter(
                values,
                y + np.linspace(-0.07, 0.07, subjects),
                color=colors[j],
                alpha=0.42,
                s=16,
                linewidth=0,
            )
            left.scatter(
                values.mean(),
                y,
                marker="D",
                color=colors[j],
                s=42,
                label=label if i == 0 else None,
            )
    left.set_yticks(
        range(3), ["Shift clock 12 h", "Reverse recent values", "Mask day/week lags"]
    )
    left.invert_yaxis()
    left.set(
        xlabel="Change in point AP (altered − intact)",
        title="A   Input sensitivity on point anomalies",
    )
    left.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.35), ncol=2)
    sub = pd.read_csv(root / "subtypes.csv").query(
        'policy == "test_normal_5pct" and type == "Collective"'
    )
    sub = sub.pivot(index="key", columns="model", values="event_recall")
    sub = sub.loc[["level_shift", "variance_increase", "amplitude_reduction"]]
    for j, (name, label) in enumerate(
        [("Stats", "Two statistics"), ("Hybrid", "Full hybrid")]
    ):
        right.barh(
            np.arange(3) + (j - 0.5) * 0.34,
            100 * sub[name],
            height=0.31,
            label=label,
            color=colors[j],
        )
    right.set_yticks(
        range(3), ["Level shift", "Variance increase", "Amplitude reduction"]
    )
    right.invert_yaxis()
    right.set(
        xlabel="Event recall (%) at a 5% test-normal budget",
        xlim=(0, 105),
        title="B   Contribution by collective subtype",
    )
    right.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, -0.35), ncol=2)
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.15)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    fig.savefig(
        root / "sensitivity_and_subtypes.png",
        dpi=180,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
