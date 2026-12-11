"""Record development-only SECANT v3 baselines and benchmark sensitivity."""

import argparse
import csv
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import hc_measure as hc
from src.run import atomic_write, write_json

OUTPUT = ROOT / "results/hillclimb"
DATASET = "synth_dev2"
FIELDS = ("id", "rq", "hypothesis", "change", "before", "after", "delta", "tests", "verdict", "note")


def paired_point(frames, left, right, key):
    index = ["source", "series_id", "seed"]
    a, b = (frames[name][0].loc[lambda f: f.key == key].set_index(index)["PR-AUC"] for name in (left, right))
    pairs = a.to_frame("left").join(b.to_frame("right"), how="inner")
    groups = pairs.groupby("source").mean()
    difference = (groups.left - groups.right).to_numpy()
    draws = difference[hc.sample_indices(len(difference))].mean(axis=1)
    return dict(key=key, lstm=float(groups.left.mean()), lstm_untrained=float(groups.right.mean()),
                delta=float(difference.mean()), ci95=hc.ci(draws, len(difference)), sources=len(difference),
                passed=bool(difference.mean() > 0))


def sensitivity(frames, reports):
    calendar = reports["rq3__calendar_median"]["pr_auc"]["value"]
    lstm = reports["rq3__lstm"]["pr_auc"]["value"]
    local = [paired_point(frames, "lstm", "lstm_untrained", f"local_spike:{k}") for k in (2, 3)]
    entries = hc.evaluate.manifest_entries(hc.DATA_ROOT / DATASET)
    contextual_cases = []
    for kind in hc.SUBTYPES["Contextual"]:
        by_model = {}
        for model in ("calendar_median", "lstm"):
            selected = frames[model][0].loc[lambda frame: frame.key.eq(kind)].copy()
            passed = selected.series_id.map(lambda sid: entries[sid]["type_gate_passed"])
            all_sources = selected.groupby("source")["PR-AUC"].mean()
            passed_sources = selected[passed].groupby("source")["PR-AUC"].mean()
            by_model[model] = dict(all_cases=hc.number(all_sources.mean()),
                                   gate_passed=hc.number(passed_sources.mean()),
                                   sources=len(all_sources), gate_passed_sources=len(passed_sources))
        contextual_cases.append(dict(subtype=kind, **by_model))
    global_recall = {}
    for model, (frame, _) in frames.items():
        selected = frame.loc[frame.key.eq("global_spike:5") & frame["Event Recall"].notna()]
        events = int(selected.events.sum())
        hits = int(np.rint((selected["Event Recall"] * selected.events).sum()))
        by_source = {}
        for source, rows in selected.groupby("source"):
            source_events = int(rows.events.sum())
            source_hits = int(np.rint((rows["Event Recall"] * rows.events).sum()))
            by_source[source] = dict(detected=source_hits, events=source_events)
        global_recall[model] = dict(detected=hits, events=events, event_recall=hits / events if events else None,
                                    by_source=by_source)
    # Interpret approximately 100% as at least 95%, with every model present.
    global_passed = all(row["event_recall"] is not None and row["event_recall"] >= .95
                        for row in global_recall.values())
    return {"contextual": dict(calendar_median=calendar, lstm=lstm, passed=calendar > lstm,
                               by_subtype=contextual_cases),
            "local_2_3": dict(comparisons=local, passed=all(row["passed"] for row in local)),
            "global_5": dict(models=global_recall, minimum_recall=.95, passed=global_passed),
            "harness_frozen": calendar > lstm and all(row["passed"] for row in local) and global_passed}


def write_baselines(frames, errors, failures):
    models = [name for base in hc.MODELS for name in [base, *([f"{base}_untrained"] if base in hc.LEARNED else [])]]
    baseline = OUTPUT / "baseline"
    baseline.mkdir(parents=True, exist_ok=True)
    reports, lines = {}, []
    for rq in hc.TARGETS:
        for model in models:
            key = f"rq{rq}__{model}"
            report = hc.report(frames, errors, failures, DATASET, model, rq, hc.SEEDS)
            reports[key] = report
            write_json(baseline / f"{key}.json", report)
            comparator = report["best_no_training_baseline"]
            gain = report["learning_gain"]
            delta = None if gain is None else gain["value"]
            paired = None if gain is None else gain["paired_candidate_pr_auc"]
            lines.append(dict(id=key, rq=rq, hypothesis="", change=model,
                              before="" if delta is None else round(paired - delta, 8),
                              after="" if paired is None else round(paired, 8),
                              delta="" if delta is None else round(delta, 8),
                              tests=f"measurement errors={report['errors']}", verdict="baseline",
                              note="" if comparator is None else f"{hc.HORIZONS.get(model.removesuffix('_untrained'), '2h')}, best statistical baseline={comparator['model']}"))
    decisions = OUTPUT / "decision.tsv"
    generated = {row["id"] for row in lines}
    if decisions.is_file():
        with decisions.open(newline="") as handle:
            prior = csv.DictReader(handle, delimiter="\t")
            if tuple(prior.fieldnames or ()) != FIELDS:
                raise ValueError(f"unexpected columns in {decisions}")
            lines.extend(row for row in prior if row["id"] not in generated or row["verdict"] != "baseline")

    def write_table(path):
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, FIELDS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(lines)

    atomic_write(decisions, write_table)
    if len(frames) != len(models):
        raise RuntimeError(f"missing baseline measurements: {sorted(set(models) - frames.keys())}")
    result = sensitivity(frames, reports)
    result["measurement_errors"] = errors + len(failures)
    result["harness_frozen"] &= not any(report["errors"] for report in reports.values())
    write_json(baseline / "sensitivity.json", result)
    print(hc.json_text(result), end="")
    return int(bool(errors or failures or any(report["errors"] for report in reports.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-workspace", type=Path, help="temporary workspace for resuming development scores")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    with tempfile.TemporaryDirectory(prefix="secant-hc-baseline-") as directory:
        score_root = args.score_workspace or Path(directory)
        frames, errors, failures = hc.collect(DATASET, hc.MODELS, hc.SEEDS, score_root)
    return write_baselines(frames, errors, failures)


if __name__ == "__main__":
    from scripts.hc_benchmark import main

    raise SystemExit(main())
