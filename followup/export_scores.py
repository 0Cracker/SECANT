"""Export the aligned, derived scores used in the SECANT supplementary analyses."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def detector_scores(data, sid, seed, val):
    from scripts import fusion_v3 as fusion
    from scripts import hc_measure as hc
    from scripts import stat_compare as stat

    def score(name):
        seed_id = 0 if name in (*hc.BASELINES, *stat.NEW) else seed
        return data.scores[sid, name, seed_id][1]

    forecast, calendar, segment, median = fusion.COMPOSITIONS["mixed"]
    names = (
        forecast,
        calendar,
        segment,
        median,
        forecast + "_untrained",
        calendar + "_untrained",
        *stat.NEW,
    )
    tails = {name: fusion.neg_log_p(score(name), val) for name in names}

    def combine(*members):
        return 2 * np.column_stack([tails[m] for m in members]).sum(axis=1)

    controls = (segment, median)
    models = {
        "Stats": combine(*controls),
        "Forecast + stats": combine(forecast, *controls),
        "Hybrid": combine(forecast, calendar, *controls),
        "Calendar": score(calendar),
        "STL": score("stl_resid"),
        "Calendar + stats": combine(calendar, *controls),
        "Random forecast + stats": combine(forecast + "_untrained", *controls),
        "Random calendar + stats": combine(calendar + "_untrained", *controls),
        "Random pair + stats": combine(
            forecast + "_untrained", calendar + "_untrained", *controls
        ),
        "Statistical trio": combine(*stat.NEW),
        "Rolling statistics": score("rolling_stats"),
        "Rolling Z": score("rolling_z"),
        "Moving average": score("moving_average"),
        "Segment statistics": score(segment),
        "Calendar median": score(median),
        "Forecast": score(forecast),
        "LSTM AE": score("lstm_ae"),
    }
    models["Learned pair"] = combine(forecast, calendar)
    np.testing.assert_array_equal(models["Hybrid"], score(stat.HYBRID))
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repository.resolve()))
    import pandas as pd

    from scripts import hc_measure as hc
    from scripts import stat_compare as stat
    from src.run import window_steps
    from src.scoring import threshold_points

    data = stat.load("synth_eval2")
    chosen = json.loads((stat.OUT / "dev_window_choice.json").read_text())["chosen"]
    for detector in stat.NEW:
        stat.add_detector(data, detector, chosen[detector])
    arrays, index = {}, []
    for sid, (entry, series) in data.inputs.items():
        key = data.keys[sid]
        rq = next((i for i in (1, 2, 3) if key in hc.TARGETS[i]), None)
        if rq is None:
            continue
        test = series.splits == "test"
        val = series.splits == "val"
        nv = val & (series.labels == 0)
        assert np.all(nv == val)
        test_start = np.flatnonzero(test)[0]
        events = [
            (e.start - test_start, e.stop - test_start)
            for e in data.events[sid]
            if test[e.start]
        ]
        for seed in hc.SEEDS:
            models = detector_scores(data, sid, seed, val)
            scores = np.column_stack(list(models.values()))
            assert np.isfinite(scores[test]).all() and events
            w = window_steps("24h", float(entry["interval_minutes"]))
            validation = threshold_points(pd.DataFrame(scores), series, w)
            assert validation.count().min() >= 50
            # The 5% validation policy uses all finite normal validation scores.
            validation_bounds = []
            for values in models.values():
                normal = np.sort(values[nv & np.isfinite(values)])
                assert len(normal) >= 50
                validation_bounds.append(
                    float(np.nextafter(normal[-1 - int(0.05 * len(normal))], np.inf))
                )
            ident = f"c{len(index)}"
            arrays[ident] = scores[test]
            arrays[ident + "_y"] = np.asarray(series.labels[test], dtype=np.uint8)
            index.append(
                {
                    "id": ident,
                    "series": sid,
                    "source": entry["source"],
                    "seed": seed,
                    "key": key,
                    "type": stat.TYPES[rq],
                    "events": events,
                    "cutoffs": validation.quantile(0.99).tolist(),
                    "validation_5pct": validation_bounds,
                    "interval_minutes": float(entry["interval_minutes"]),
                }
            )
    arrays["models"] = np.asarray(list(models))
    arrays["index"] = np.asarray(json.dumps(index, default=int))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **arrays)


if __name__ == "__main__":
    main()
