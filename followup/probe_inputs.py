"""Replay S1 models, then perturb one group of inputs at inference on the same Point files."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

PROBES = ("intact", "reverse_value_history", "shift_clock_12h", "mask_day_week_lags")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--untrained", action="store_true", help="Probe the matched initial weights."
    )
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path.insert(0, str(repo))
    from scripts import hc_measure as hc
    from src.data import load_series, window_ends
    from src.run import worker_init
    from src.train import Settings, WindowBatches, fit

    worker_init()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = "synth_eval2"
    keys = hc.candidate_keys(dataset)
    model_name = "context_lstm_untrained" if args.untrained else "context_lstm"
    score_root = repo / "results/scores" / dataset / model_name
    series_root = repo / "data/eval" / dataset / "series"
    rows = []
    for meta_file in sorted(score_root.glob("w*/seed*.json")):
        scores = pd.read_parquet(meta_file.with_suffix(".parquet")).groupby("series_id")
        for group in json.loads(meta_file.read_text())["groups"]:
            ids = sorted(s for s in group["members"] if keys[s] in hc.TARGETS[1])
            if not ids:
                continue
            settings = Settings(**group["settings"])
            source = group["fit_group"]
            series = load_series(series_root / (ids[0] + ".csv"))
            model = fit(
                series,
                "context_lstm",
                settings,
                measure_initial=True,
                untrained=args.untrained,
            ).model.eval()
            for sid in ids:
                series = load_series(series_root / (sid + ".csv"))
                windows = WindowBatches(series, "context_lstm", settings, fitting=False)
                ends = window_ends(series, settings.window, reconstruction=False)
                ends = ends[series.splits[ends] != "train"]
                all_scores = {p: [] for p in PROBES}
                with torch.inference_mode():
                    for batch in torch.as_tensor(ends).split(settings.batch_size):
                        x, y, c = windows.batch(batch)
                        for probe in PROBES:
                            history, context = x.clone(), c.clone()
                            if probe == "reverse_value_history":
                                history[:, :, 0] = x[:, :, 0].flip(1)
                            elif probe == "shift_clock_12h":
                                history[:, :, 1:3] *= -1
                                context[:, :2] *= -1
                            elif probe == "mask_day_week_lags":
                                history[:, :, 5:] = 0
                                context[:, 4:] = 0
                            errors = (
                                (model(history, context) - y).square().flatten().numpy()
                            )
                            all_scores[probe].append(errors)
                test = series.splits[ends] == "test"
                labels = series.labels[ends][test]
                stored = scores.get_group(sid).sort_values("timestamp")
                np.testing.assert_array_equal(
                    pd.to_datetime(stored.timestamp, utc=True).array.asi8,
                    series.timestamps.as_unit(stored.timestamp.dt.unit).asi8,
                )
                for probe in PROBES:
                    values = np.concatenate(all_scores[probe])
                    if probe == "intact":
                        np.testing.assert_allclose(
                            values, stored.raw.to_numpy()[ends], atol=1e-6, rtol=1e-5
                        )
                    values = values[test]
                    rows.append(
                        {
                            "source": source,
                            "seed": settings.seed,
                            "key": keys[sid],
                            "series": sid,
                            "probe": probe,
                            "ap": average_precision_score(labels, values),
                            "normal_mse": values[labels == 0].mean(),
                        }
                    )
            print(source, settings.seed, "verified", flush=True)
    frame = pd.DataFrame(rows)
    expected_cases = 160 * len(hc.SEEDS) * len(PROBES)
    if (
        len(frame) != expected_cases
        or frame.duplicated(["series", "seed", "probe"]).any()
    ):
        raise ValueError(
            f"Expected {expected_cases} distinct input-probe rows, got {len(frame)}"
        )
    prefix = "probe_untrained" if args.untrained else "probe"
    frame.to_csv(args.output / f"{prefix}_cases.csv", index=False)


if __name__ == "__main__":
    main()
