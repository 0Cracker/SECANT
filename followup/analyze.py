"""Regenerate the FPR–event recall figure and nested Fisher ablation tables."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import average_precision_score

MODELS = ["Stats", "Stats + forecast", "Fisher Hybrid", "Calendar LSTM", "STL"]
TYPES = ["Point", "Collective", "Contextual"]
BUDGETS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10]
COLORS = ["#853856", "#086987", "#86712b"]


def by_source(rows, metrics, fields):
    frame = pd.DataFrame(rows)
    # Average replicas within a strength, then strengths within seed, then seeds.
    keys = fields + ["source", "seed", "key"]
    return (
        frame.groupby(keys)[metrics]
        .mean()
        .groupby(level=keys[:-1])
        .mean()
        .groupby(level=fields + ["source"])
        .mean()
        .reset_index()
    )


def run(scores_path, output):
    output.mkdir(parents=True, exist_ok=True)
    curve_rows, ap_rows = [], []
    with np.load(scores_path, allow_pickle=False) as archive:
        if archive["models"].tolist()[:5] != [
            "Stats",
            "Forecast + stats",
            "Hybrid",
            "Calendar",
            "STL",
        ]:
            raise ValueError("Unexpected score column order")
        for c in json.loads(str(archive["index"])):
            scores, labels = archive[c["id"]], archive[c["id"] + "_y"]
            assert labels.sum() and (labels == 0).any()
            identity = {k: c[k] for k in ("source", "seed", "type", "key")}
            ap_rows.append(
                dict(
                    identity,
                    **{
                        name: average_precision_score(labels, scores[:, j])
                        for j, name in enumerate(MODELS[:3])
                    },
                )
            )
            for j in (2, 3, 4):
                normals = np.sort(scores[labels == 0, j])
                peaks = np.asarray([scores[lo:hi, j].max() for lo, hi in c["events"]])
                for budget in [*BUDGETS, -1]:
                    if budget < 0:
                        threshold = c["cutoffs"][j]
                    else:
                        allowed = int(np.floor(budget * len(normals)))
                        threshold = np.nextafter(normals[-1 - allowed], np.inf)
                    fpr, recall = (
                        (normals >= threshold).mean(),
                        (peaks >= threshold).mean(),
                    )
                    assert budget < 0 or fpr <= budget + 1e-12
                    curve_rows.append(
                        dict(
                            identity,
                            model=MODELS[j],
                            budget=budget,
                            fpr=fpr,
                            recall=recall,
                        )
                    )
    src = by_source(curve_rows, ["fpr", "recall"], ["type", "model", "budget"])
    src.to_csv(output / "curve_by_source.csv", index=False)
    curve = (
        src.groupby(["type", "model", "budget"])[["fpr", "recall"]].mean().reset_index()
    )
    curve.to_csv(output / "curve.csv", index=False)
    src_ap = by_source(ap_rows, MODELS[:3], ["type"])
    src_ap.to_csv(output / "ablation_by_source.csv", index=False)
    rows = []
    for kind, sub in src_ap.groupby("type"):
        values = sub[MODELS[:3]].to_numpy()
        rng = np.random.default_rng(0)
        boot = values[rng.integers(len(values), size=(1000, len(values)))].mean(axis=1)
        for j, model in enumerate(MODELS[:3]):
            delta = values[:, j].mean() - values[:, j - 1].mean() if j else None
            ci = (
                np.quantile(boot[:, j] - boot[:, j - 1], [0.025, 0.975])
                if j
                else [None, None]
            )
            rows.append(
                {
                    "type": kind,
                    "model": model,
                    "sources": len(sub),
                    "ap": values[:, j].mean(),
                    "delta_from_previous": delta,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                }
            )
    pd.DataFrame(rows).to_csv(output / "ablation.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharey=True)
    for ax, kind in zip(axes, TYPES):
        for model, color in zip(MODELS[2:], COLORS):
            sub = curve[(curve.type == kind) & (curve.model == model)]
            points = sub[sub.budget >= 0].sort_values("budget")
            ax.plot(
                100 * points.fpr,
                100 * points.recall,
                color=color,
                marker=".",
                label=model,
            )
            operating = sub[sub.budget < 0]
            ax.scatter(
                100 * operating.fpr,
                100 * operating.recall,
                marker="D",
                s=30,
                facecolors="white",
                edgecolors=color,
                zorder=4,
            )
        ax.set(title=kind, xlim=(0, 10.3), ylim=(0, 100), xlabel="Normal-point FPR (%)")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Event recall (%)")
    handles, names = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="", marker="D", mfc="white", mec="black"))
    fig.legend(
        handles,
        names + ["Validation 99th percentile"],
        ncol=4,
        loc="lower center",
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(output / "matched_fpr.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.scores, args.output)
