"""Summarize W15 synth_dev results: source-macro PR-AUC / event recall with source bootstrap."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/w15"
GROUPS = {
    "amplitude_reduction": ["amplitude_reduction"],
    "level_shift": ["level_shift"],
    "variance_increase": ["variance_increase"],
    "collective3": ["amplitude_reduction", "level_shift", "variance_increase"],
    "contextual": ["offpeak_peak", "peak_missing", "day_profile_swap"],
    "global_spike": ["global_spike"],
}


def source_table(frame, metric):
    return frame.groupby(["model", "aggregation", "source"])[metric].mean().unstack("source")


def boot(values, samples=1000, seed=0):
    values = values[np.isfinite(values)]
    idx = np.random.default_rng(seed).integers(0, len(values), (samples, len(values)))
    return values.mean(), *np.quantile(values[idx].mean(1), [0.025, 0.975])


def main():
    df = pd.read_csv(OUT / "per_series.csv")
    rows = []
    for group, subtypes in GROUPS.items():
        part = df[df.subtype.isin(subtypes)]
        for metric in ("pr_auc", "event_recall"):
            table = source_table(part, metric)
            for (model, agg), values in table.iterrows():
                est, lo, hi = boot(values.to_numpy())
                rows.append(dict(group=group, metric=metric, model=model, aggregation=agg,
                                 estimate=est, ci_low=lo, ci_high=hi, sources=int(values.notna().sum()),
                                 events=int(part[(part.model == model) & (part.aggregation == agg)]
                                            .drop_duplicates("series_id").events.sum())))
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    def diff(group, a, b, agg_a="point", agg_b="point", metric="pr_auc"):
        part = df[df.subtype.isin(GROUPS[group])]
        t = source_table(part, metric)
        d = (t.loc[(a, agg_a)] - t.loc[(b, agg_b)]).to_numpy()
        est, lo, hi = boot(d)
        return dict(group=group, a=f"{a}/{agg_a}", b=f"{b}/{agg_b}", metric=metric,
                    diff=est, ci_low=lo, ci_high=hi)

    comparisons = []
    for g in ("amplitude_reduction", "collective3"):
        for m in ("pr_auc", "event_recall"):
            comparisons += [
                diff(g, "ae_latent_maha", "ae_recon_end", metric=m),
                diff(g, "ae_latent_knn", "ae_recon_end", metric=m),
                diff(g, "ae_latent_maha", "ae_latent_maha_untrained", metric=m),
                diff(g, "ae_latent_maha", "saved_lstm", metric=m),
                diff(g, "var_two_sided", "var_up_only", metric=m),
                diff(g, "var_two_sided", "saved_segment_statistics", metric=m),
            ]
    for m in ("pr_auc", "event_recall"):
        comparisons += [
            diff("contextual", "cal_trend1d", "cal", metric=m),
            diff("contextual", "cal_trend7d", "cal", metric=m),
            diff("contextual", "cal", "cal", "persist", "point", metric=m),
            diff("level_shift", "cal_trend1d", "cal", metric=m),
            diff("level_shift", "cal_trend7d", "cal", metric=m),
        ]
    pd.DataFrame(comparisons).to_csv(OUT / "comparisons.csv", index=False)
    pd.set_option("display.width", 200)
    for g in GROUPS:
        s = summary[(summary.group == g) & (summary.metric == "pr_auc")]
        print(f"\n== {g} PR-AUC")
        print(s.pivot(index="model", columns="aggregation", values="estimate").round(3))
    print(pd.DataFrame(comparisons).round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
