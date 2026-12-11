"""Replay the 12 locked contrasts from stored scores and run paired real-label controls."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from scripts import fusion_v3 as fusion
    from scripts import hc_measure as hc
    from scripts import p3_final as p3

    args.output.mkdir(parents=True, exist_ok=True)
    original = {r["id"]: r for r in json.loads((p3.OUT / "primary.json").read_text())}
    with tempfile.TemporaryDirectory() as temp:
        workspace = Path(temp)
        (workspace / "scores").mkdir()
        datasets = {}
        for dataset, saved in p3.DATASETS.items():
            (workspace / "scores" / dataset).symlink_to(p3.RESULTS / "scores" / saved)
            config = hc.fit_config(dataset, p3.MODELS, hc.SEEDS)
            datasets[dataset] = p3.read_data(dataset, workspace, config)
        replay = p3.primary(datasets)
        assert (
            all(r == original[r["id"]] for r in replay)
            and len(replay) == len(original) == 12
        )
        fields = [
            "id",
            "dataset",
            "candidate",
            "reference_model",
            "sources",
            "value",
            "reference",
            "difference",
            "ci95",
            "holm_p",
            "decision",
        ]
        pd.DataFrame(replay)[fields].to_csv(
            args.output / "primary_replay.csv", index=False
        )
        rows = []
        for dataset in (p3.NAB, p3.MICROSOFT):
            data = datasets[dataset]
            for sid, (_, series) in data.inputs.items():
                valid = (series.splits == "val") & (series.labels == 0)
                for seed in hc.SEEDS:
                    for name, members in {
                        "stats_pair": ("segment_statistics", "calendar_median"),
                        "random_pair_plus_stats": (
                            "lstm_untrained",
                            "context_lstm_calendar_untrained",
                            "segment_statistics",
                            "calendar_median",
                        ),
                    }.items():
                        components = [
                            fusion.component(data.scores, sid, m, seed) for m in members
                        ]
                        raw = np.column_stack(
                            [fusion.neg_log_p(s, valid) for _, s in components]
                        )
                        data.scores[sid, name, seed] = (
                            max(w for w, _ in components),
                            2 * raw.sum(1),
                        )
            for ref in (
                "context_lstm_calendar",
                "segment_statistics",
                "stats_pair",
                "random_pair_plus_stats",
            ):
                value = p3.pair_estimate(data, (p3.FISHER, ref), None)
                rows.append(
                    {
                        "dataset": dataset,
                        "baseline": ref,
                        "sources": value["sources"],
                        "hybrid": value["value"],
                        "reference": value["reference"],
                        "difference": value["difference"],
                        "low": value["ci95"][0],
                        "high": value["ci95"][1],
                    }
                )
        pd.DataFrame(rows).to_csv(args.output / "real_controls.csv", index=False)


if __name__ == "__main__":
    main()
