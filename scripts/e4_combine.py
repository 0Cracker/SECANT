"""Compare complementary detections and evaluate the pre-specified E4 combinations."""

import argparse
import hashlib
import itertools
import multiprocessing as mp
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from scripts.evaluate import (AGGREGATIONS, FRAME_NAMES, csv_write, evaluate_records, evaluation_inputs, indexed_positive,
                              model_records, normal_train, output_tables, paired_rows, read_events, scopes_for,
                              zero_train_variance)
from src.models import LEARNED_MODELS
from src.run import atomic_write, model_spec, read_config


TYPES = ("Point", "Collective", "Contextual")
EVENT_KEYS = ["dataset", "series_id", "source", "event_id", "start", "stop", "anomaly_type", "subtype"]
THRESHOLD_EXCLUSIONS = {("real_microsoft", "app1-01"), ("real_microsoft", "app1-05")}


def development_selection(config, e0):
    models = config["models"]
    selections = pd.read_csv(e0 / "w_selection.csv")
    horizons = selections[selections.selected].set_index("model").horizon.to_dict()
    horizons = {model: horizons[model] if model in LEARNED_MODELS else config["baseline_horizon"]
                for model in models}
    scores = pd.read_csv(e0 / "summary.csv").query(
        "dataset == 'synth_dev' and interval == 'all' and aggregation == 'point' and metric == 'PR-AUC'")
    scores = scores.set_index(["model", "horizon", "scope"])
    rows = []
    for kind in TYPES:
        candidates = scores.loc[[(model, horizons[model], f"type:{kind}") for model in models]].reset_index()
        top = candidates.estimate.max()
        tied = np.isclose(candidates.estimate, top, rtol=0, atol=1e-12)
        choice = np.flatnonzero(tied)[0]
        candidates = candidates[["model", "horizon", "estimate", "units", "events"]].copy()
        rows.append(candidates.assign(anomaly_type=kind, tied_for_top=tied,
                                      selected=np.arange(len(models)) == choice))
    selection = pd.concat(rows, ignore_index=True)
    compositions = dict(config["compositions"], **{"H-dev": selection[selection.selected].model.tolist()})
    return horizons, compositions, selection


def eligible_inputs(folder):
    return {sid: (entry, series) for sid, entry, series in evaluation_inputs(folder)
            if not zero_train_variance(normal_train(series))}


def data_audit(data_root, datasets):
    rows = []
    for dataset in sorted(datasets):
        folder = data_root / dataset
        for sid, _, series in evaluation_inputs(folder):
            train = normal_train(series)
            val = series.frame.value[series.splits == "val"]
            excluded = zero_train_variance(train)
            rows.append(dict(dataset=dataset, series_id=sid, train_normal_points=len(train),
                             train_normal_std=0.0 if excluded else train.std(), train_normal_min=train.min(),
                             train_normal_max=train.max(), val_min=val.min(), val_max=val.max(), excluded=excluded))
    return pd.DataFrame(rows)


def read_single_scores(dataset, inputs, specs, seeds, results_root):
    values = defaultdict(dict)
    for model, horizon in specs.items():
        _, _, _, latent, horizons = model_spec(model, (horizon,))
        model_seeds = seeds if model in LEARNED_MODELS else seeds[:1]
        records = model_records(dataset, model, horizons, latent, model_seeds, results_root, inputs)
        for sid, _, window, seed, raw in records:
            values[sid][model, seed] = (window, raw)
    return values


def event_groups(frame):
    yield "overall", frame
    for kind, group in frame.groupby("anomaly_type", sort=True):
        yield f"type:{kind}", group
        for subtype, subgroup in group.groupby("subtype", sort=True):
            if subtype:
                yield f"subtype:{kind}/{subtype}", subgroup


def detection_complement(matrix_path, specs, seeds):
    # Use the same evaluable event rows for every comparison, including the ten-model union.
    matrix = pd.read_csv(matrix_path, keep_default_na=False, dtype={"event_id": str})
    cols = [f"{model}/{horizon}/seed{seed}/point" for model, horizon in specs.items()
            for seed in (seeds if model in LEARNED_MODELS else seeds[:1])]
    excluded = pd.MultiIndex.from_frame(matrix[["dataset", "series_id"]]).isin(THRESHOLD_EXCLUSIONS)
    actual = matrix[cols].eq("").any(axis=1)
    if not np.array_equal(excluded, actual):
        raise ValueError("selected-W point score threshold exclusions differ from the two expected series")
    excluded_events = matrix.loc[excluded, EVENT_KEYS]
    matrix = matrix.loc[~excluded].copy()
    pairs, recall = [], []
    for seed in seeds:
        col_map = {f"{model}/{horizon}/seed{seed if model in LEARNED_MODELS else seeds[0]}/point": model
                   for model, horizon in specs.items()}
        hits = matrix[EVENT_KEYS + list(col_map)].rename(columns=col_map)
        hits = hits.astype({model: float for model in specs})
        for dataset, frame in hits.groupby("dataset", sort=True):
            for scope, group in event_groups(frame):
                labels = group[list(specs)].to_numpy(dtype=bool)
                key = dict(dataset=dataset, scope=scope, seed=seed, events=len(group))
                for model, counts in zip([*specs, "oracle"], [*labels.sum(axis=0), labels.any(axis=1).sum()]):
                    recall.append(dict(key, model=model, detected=counts, recall=counts / len(group)))
                for (i, a), (j, b) in itertools.combinations(enumerate(specs), 2):
                    left, right = labels[:, i], labels[:, j]
                    a_only, b_only = (left & ~right).sum(), (right & ~left).sum()
                    both, neither = (left & right).sum(), (~left & ~right).sum()
                    pairs.append(dict(key, model_a=a, model_b=b, a_only=a_only, b_only=b_only, both=both,
                                      neither=neither, a_recall=(a_only + both) / len(group),
                                      b_recall=(b_only + both) / len(group),
                                      union_recall=(len(group) - neither) / len(group),
                                      one_only_fraction=(a_only + b_only) / len(group)))
    by_seed = pd.DataFrame(pairs)
    pair_keys = ["dataset", "scope", "model_a", "model_b"]
    pair_means = by_seed.drop(columns="seed").groupby(pair_keys, sort=True, as_index=False).mean()
    pair_means["one_only_lt_05"] = pair_means.one_only_fraction.lt(.05)
    single_seed = pd.DataFrame(recall)
    single_means = single_seed.drop(columns="seed").groupby(["dataset", "scope", "model"], as_index=False).mean()
    best_names = single_means[single_means.model.ne("oracle")].sort_values(
        ["recall", "model"], ascending=[False, True]).drop_duplicates(["dataset", "scope"])
    oracle = single_means[single_means.model.eq("oracle")].drop(columns="model").merge(
        best_names.drop(columns="events"), on=["dataset", "scope"], suffixes=("_oracle", "_best"),
        validate="one_to_one")
    oracle["delta"] = oracle.recall_oracle - oracle.recall_best
    return by_seed, pair_means, single_seed, single_means, oracle, excluded_events


def spearman(a, b, mask):
    from scipy.stats import rankdata

    keep = mask & np.isfinite(a) & np.isfinite(b)
    left, right = a[keep], b[keep]
    count = len(left)
    if count < 2 or np.min(left) == np.max(left) or np.min(right) == np.max(right):
        return count, np.nan
    return count, np.corrcoef(rankdata(left), rankdata(right))[0, 1]


def correlate_dataset(task):
    dataset, data_root, results_root, specs, seeds = task
    folder = data_root / dataset
    inputs = eligible_inputs(folder)
    scores = read_single_scores(dataset, inputs, specs, seeds, results_root)
    events = read_events(folder)
    rows = []
    for sid, (entry, series) in sorted(inputs.items()):
        source = entry.get("source", sid) if dataset.startswith("synth_") else sid
        test = series.splits == "test"
        normal = test & (series.labels == 0)
        test_events = tuple(event for event in events.get(sid, ()) if test[event.start])
        scopes = {scope: test & indexed_positive(len(test), group) for scope, group in scopes_for(test_events)}
        for seed in seeds:
            for a, b in itertools.combinations(specs, 2):
                left = scores[sid][a, seed if a in LEARNED_MODELS else seeds[0]][1]
                right = scores[sid][b, seed if b in LEARNED_MODELS else seeds[0]][1]
                n_normal, rho_normal = spearman(left, right, normal)
                for scope, positive in scopes.items():
                    n_event, rho_event = spearman(left, right, positive)
                    rows.append(dict(dataset=dataset, series_id=sid, source=source, scope=scope, seed=seed,
                                     model_a=a, model_b=b, normal_points=n_normal, event_points=n_event,
                                     rho_normal=rho_normal, rho_event=rho_event))
    return rows


def summarize_correlations(frame):
    keys = ["dataset", "scope", "model_a", "model_b"]
    measures = ["rho_normal", "rho_event"]
    sources = frame.groupby([*keys, "seed", "source"], sort=True)[measures].mean()
    per_seed = sources.groupby(level=[*keys, "seed"]).mean().reset_index()
    means = per_seed.groupby(keys, sort=True)[measures].mean()
    counts = frame.groupby([*keys, "series_id"])[measures].mean().groupby(level=keys).count()
    return per_seed, means.join(counts.add_prefix("series_")).reset_index()


def normalize(raw, normal_val, method):
    finite = np.isfinite(raw)
    reference = raw[normal_val & finite].astype(float)
    if not reference.size:
        raise ValueError("a detector has no finite normal validation scores")
    out = np.full(len(raw), np.nan)
    if method == "rank":
        out[finite] = np.searchsorted(np.sort(reference), raw[finite], side="right") / len(reference)
    else:
        scale = reference.std()
        if reference.min() == reference.max():
            scale = 0.0
        out[finite] = (raw[finite] - reference.mean()) / (scale or 1.0)
    return out


def hybrid_id(composition, method, omitted=None):
    suffix = f"/without_{omitted}" if omitted else ""
    return f"{composition}/{method}{suffix}"


def combined_records(inputs, scores, members, method, seeds, diagnostics, dataset, name):
    reducer = np.mean if method == "mean" else np.max
    for sid, (_, series) in sorted(inputs.items()):
        normal_val = (series.splits == "val") & (series.labels == 0)
        positive = (series.splits == "test") & (series.labels == 1)
        normal = (series.splits == "test") & (series.labels == 0)
        for seed in seeds:
            components = [scores[sid][model, seed if model in LEARNED_MODELS else seeds[0]] for model in members]
            raw = reducer([normalize(values, normal_val, method) for _, values in components], axis=0)
            val = raw[normal_val & np.isfinite(raw)]
            for domain, mask in (("normal", normal), ("event", positive)):
                test = raw[mask & np.isfinite(raw)]
                diagnostics.append(dict(dataset=dataset, series_id=sid, model=name, seed=seed, domain=domain,
                                        finite_points=len(test), top_percentile_points=int((test == 1).sum())
                                        if method == "rank" else None, val_median=float(np.median(val))))
            yield sid, ("combined",), max(window for window, _ in components), seed, raw


def evaluate_hybrids(task):
    dataset, data_root, results_root, specs, seeds, options, methods, name, members = task
    folder = data_root / dataset
    inputs = eligible_inputs(folder)
    events = read_events(folder)
    scores = read_single_scores(dataset, inputs, {model: specs[model] for model in members}, seeds, results_root)
    variants = [(None, members)]
    if name != "H-dev":
        variants.extend((omitted, [member for member in members if member != omitted]) for omitted in members)
    collections, diagnostics = [], []
    for omitted, subset in variants:
        for method in methods:
            hybrid = hybrid_id(name, method, omitted)
            # A deterministic combination has the same scores and metrics for every seed.
            run_seeds = seeds if any(model in LEARNED_MODELS for model in subset) else seeds[:1]
            records = combined_records(inputs, scores, subset, method, run_seeds, diagnostics, dataset, hybrid)
            collections.append(evaluate_records(dataset, hybrid, options, inputs, events, records))
    return collections, diagnostics


def select_single_rows(path, specs, seeds):
    frame = pd.read_csv(path)
    frame = frame[frame.aggregation.isin(AGGREGATIONS)]
    rows = []
    for model, horizon in specs.items():
        chosen = frame[frame.model.eq(model) & frame.horizon.eq(horizon)]
        if model not in LEARNED_MODELS:
            chosen = pd.concat([chosen.assign(seed=seed) for seed in seeds], ignore_index=True)
        rows.append(chosen)
    return pd.concat(rows, ignore_index=True)


def minimum_contrast(left, right, scopes, samples, seed, *, by_type):
    """Resample the same clustered units before recomputing both minima."""
    index = ["scope", "source", "series_id", "seed"]
    left = left[left.scope.isin(scopes)].set_index(index)["PR-AUC"]
    right = right[right.scope.isin(scopes)].set_index(index)["PR-AUC"]
    paired = pd.concat({"left": left, "right": right}, axis=1, join="inner").dropna()
    if paired.empty:
        raise ValueError(f"no paired score rows for minimum over {scopes}")
    values = paired.groupby(level=["source", "scope"]).mean().unstack("scope").reindex(
        columns=pd.MultiIndex.from_product([["left", "right"], scopes])).to_numpy()
    values = values.reshape(len(values), 2, len(scopes))
    draws = np.random.default_rng(seed).integers(len(values), size=(samples, len(values)))
    if by_type:
        point = np.nanmean(values, axis=0).min(axis=1)
        draws = values[draws]
        complete = np.isfinite(draws).any(axis=1).all(axis=(1, 2))
        draws = draws[complete]
        minima = np.nanmean(draws, axis=1).min(axis=2)
    else:
        point = values[:, :, 0].min(axis=0)
        minima = values[draws, :, 0].min(axis=1)
    delta = minima[:, 0] - minima[:, 1]
    ci = np.quantile(delta, [.025, .975]) if len(values) > 1 and len(delta) else [np.nan] * 2
    return dict(left_min=point[0], right_min=point[1], delta=point[0] - point[1], ci_low=ci[0], ci_high=ci[1],
                units=len(values), bootstrap_draws=len(delta))


def paired_comparisons(hybrids, singles, compositions, config):
    opts = config["evaluation"]
    samples, seed = opts["bootstrap_samples"], opts["bootstrap_seed"]
    full_names = [hybrid_id(name, method) for name in compositions for method in config["methods"]]
    # Choose one comparator by overall point PR-AUC on synth_eval and retain it everywhere.
    primary = singles[singles.dataset.eq("synth_eval") & singles.scope.eq("overall") & singles.aggregation.eq("point")]
    leaders = primary.groupby(["model", "source"])["PR-AUC"].mean().groupby("model").mean()
    best = leaders.reindex(config["models"]).idxmax()
    robustness, comparisons, ablations = [], [], []
    for aggregation in ("point", "window_mean", "ewma"):
        hybrid = hybrids[hybrids.aggregation.eq(aggregation)]
        single = singles[singles.model.eq(best) & singles.aggregation.eq(aggregation)]
        for name in full_names:
            left = hybrid[hybrid.model.eq(name)]
            keys = dict(hybrid=name, single=best, aggregation=aggregation)
            pair = list(paired_rows(left, single, keys, samples, seed))
            comparisons.extend(pair)
            overall = next(row for row in pair if row["dataset"] == "synth_eval" and row["scope"] == "overall")
            primary_pair = [frame[frame.dataset.eq("synth_eval")] for frame in (left, single)]
            worst_type = minimum_contrast(*primary_pair, [f"type:{kind}" for kind in TYPES], samples, seed,
                                          by_type=True)
            worst_source = minimum_contrast(*primary_pair, ["overall"], samples, seed, by_type=False)
            record = dict(keys, overall_left=overall["left_pr_auc"], overall_right=overall["right_pr_auc"],
                          overall_delta=overall["delta_pr_auc"], overall_ci_low=overall["delta_ci_low"],
                          overall_ci_high=overall["delta_ci_high"], within_002_loss=overall["delta_pr_auc"] >= -.02)
            for label, stats in (("type", worst_type), ("source", worst_source)):
                record.update({f"{label}_{key}": value for key, value in stats.items()})
            robustness.append(record)
            composition, method = name.split("/")
            if composition != "H-dev":
                for member in compositions[composition]:
                    omitted = hybrid[hybrid.model.eq(hybrid_id(composition, method, member))]
                    ablations.extend(paired_rows(left, omitted, dict(hybrid=name, removed=member,
                                                                    aggregation=aggregation), samples, seed))
    leader_table = leaders.rename("pr_auc").reset_index().assign(selected=lambda f: f.model.eq(best))
    full = hybrids[hybrids.model.isin(full_names)]
    combined = pd.concat([singles, full], ignore_index=True)
    by_source = combined.groupby(["dataset", "aggregation", "model", "scope", "source"], as_index=False)["PR-AUC"].mean()
    overall = by_source[by_source.scope.eq("overall")].groupby(
        ["dataset", "aggregation", "model"], as_index=False)["PR-AUC"].mean()
    overall["rank"] = overall.groupby(["dataset", "aggregation"])["PR-AUC"].rank(ascending=False, method="average")
    ranks = overall.pivot(index=["aggregation", "model"], columns="dataset", values="rank").reset_index()
    for dataset in ("synth_mixed", "real_nab", "real_microsoft"):
        ranks[f"{dataset}_shift"] = ranks[dataset] - ranks.synth_eval
    rank_agreement = []
    for aggregation, frame in ranks.groupby("aggregation", sort=True):
        for dataset in ("synth_mixed", "real_nab", "real_microsoft"):
            rank_agreement.append(dict(aggregation=aggregation, dataset=dataset, models=len(frame),
                                       rho=frame.synth_eval.corr(frame[dataset], method="spearman")))
    return {
        "strongest_single": leader_table, "robustness": pd.DataFrame(robustness),
        "paired_vs_single": pd.DataFrame(comparisons), "ablation": pd.DataFrame(ablations),
        "pr_auc_by_source": by_source, "dataset_ranks": ranks, "rank_agreement": pd.DataFrame(rank_agreement),
    }


def plot_complement(matrix_path, specs, seeds, pairs, curves_root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame = pd.read_csv(matrix_path).query("dataset == 'synth_eval'")
    frame = frame.sort_values(["anomaly_type", "subtype", "series_id", "start"])
    heat = np.column_stack([frame[[f"{model}/{horizon}/seed{seed}/point"
                                  for seed in (seeds if model in LEARNED_MODELS else seeds[:1])]].mean(axis=1)
                            for model, horizon in specs.items()])
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    image = ax.imshow(heat, aspect="auto", interpolation="nearest", vmin=0, vmax=1, cmap="Blues")
    counts = frame.anomaly_type.value_counts(sort=False)
    boundaries = counts.cumsum().to_numpy()
    starts = np.r_[0, boundaries[:-1]]
    ax.set_xticks(range(len(specs)), [model.replace("_", " ") for model in specs], rotation=35, ha="right")
    ax.set_yticks((starts + boundaries - 1) / 2, [f"{kind}  (n={count})" for kind, count in counts.items()])
    for boundary in boundaries[:-1]:
        ax.axhline(boundary - .5, color="#e66242", linewidth=1)
    ax.set_title("synth_eval | Event detections by anomaly type")
    fig.colorbar(image, ax=ax, label="Fraction of seeds detecting the event", ticks=[0, 1/3, 2/3, 1])
    atomic_write(curves_root / "e4_event_detection_heatmap.png", lambda path: fig.savefig(path, format="png", dpi=170))
    plt.close(fig)

    pair = pairs.query("dataset == 'synth_eval' and scope == 'overall'").sort_values("one_only_fraction")
    pos = np.arange(len(pair))
    fig, ax = plt.subplots(figsize=(9, 12), layout="constrained")
    ax.barh(pos, -100 * pair.a_only / pair.events, color="#305c9c", label="A only")
    ax.barh(pos, 100 * pair.b_only / pair.events, color="#d56336", label="B only")
    labels = ((pair.model_a + " / " + pair.model_b).str.replace("_", " ", regex=False)).tolist()
    ax.set_yticks(pos, labels, fontsize=7)
    ax.xaxis.set_major_formatter(lambda value, _: f"{abs(value):g}%")
    ax.set_xlabel("Share of events detected by exactly one model")
    ax.axvline(0, color="#111827", linewidth=.8)
    ax.set_title("synth_eval | Events detected only by A or B")
    ax.legend(loc="lower right")
    atomic_write(curves_root / "e4_pair_exclusive_detections.png", lambda path: fig.savefig(path, format="png", dpi=170))
    plt.close(fig)


def run(config, data_root, input_results, output):
    options = config["evaluation"]
    seeds = config["seeds"]
    horizons, compositions, selection = development_selection(config, input_results / "tables" / "e0")
    out = output / "tables" / "e4"
    csv_write(selection, out / "dev_selection.csv")
    csv_write(pd.DataFrame([dict(composition=name, order=i, model=model, horizon=horizons[model])
                            for name, members in compositions.items() for i, model in enumerate(members, 1)]),
              out / "composition.csv")
    audit = data_audit(data_root, [*config["datasets"], "synth_dev"])
    csv_write(audit, out / "train_variance_audit.csv")
    matrix = input_results / "tables" / "e1_e3" / "event_detection_matrix.csv"
    detection_frames = detection_complement(matrix, horizons, seeds)
    for name, frame in zip(("event_pairs_by_seed", "event_pairs", "event_recall_by_seed", "event_recall",
                            "event_oracle", "threshold_excluded_events"), detection_frames):
        csv_write(frame, out / f"{name}.csv")
    plot_complement(matrix, horizons, seeds, detection_frames[1], output / "curves")

    correlation_tasks = [(dataset, data_root, input_results, horizons, seeds) for dataset in config["datasets"]]
    combination_tasks = [(*task, options, config["methods"], name, models) for task in correlation_tasks
                         for name, models in compositions.items()]
    with ProcessPoolExecutor(max_workers=options["workers"], mp_context=mp.get_context("spawn")) as pool:
        correlation_futures = [pool.submit(correlate_dataset, task) for task in correlation_tasks]
        hybrid_futures = [pool.submit(evaluate_hybrids, task) for task in combination_tasks]
        correlations = pd.DataFrame([row for future in correlation_futures for row in future.result()])
        csv_write(correlations, out / "correlations_per_series.csv")
        cor_seed, cor_mean = summarize_correlations(correlations)
        csv_write(cor_seed, out / "correlations_by_seed.csv")
        csv_write(cor_mean, out / "correlations.csv")
        bundles, diagnostics = zip(*(future.result() for future in hybrid_futures))
    frames = {name: pd.DataFrame([row for bundle in bundles for variant in bundle for row in variant[i]])
              for i, name in enumerate(FRAME_NAMES)}
    anomalies = pd.DataFrame([row for bundle in diagnostics for row in bundle])
    csv_write(anomalies, out / "score_diagnostics.csv")
    singles = select_single_rows(input_results / "tables" / "e1_e3" / "per_series.csv", horizons, seeds)
    # Repeat only deterministic hybrid metrics for pairing with the three single-model seeds.
    hybrid_metrics = frames["per_series"]
    repeated = [hybrid_metrics]
    for name, group in hybrid_metrics.groupby("model", sort=True):
        if group.seed.nunique() == 1:
            repeated.extend(group.assign(seed=seed) for seed in seeds[1:])
    comparisons = paired_comparisons(pd.concat(repeated, ignore_index=True), singles, compositions, config)
    for name, frame in comparisons.items():
        csv_write(frame, out / f"{name}.csv")
    output_tables(config, data_root, output, frames)
    files = sorted(p for p in out.glob("*.csv") if not p.name.startswith("e1_e3_"))
    files.extend(sorted((output / "curves").glob("e4_*")))
    hashes = []
    for path in files:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        hashes.append(f"{digest}  {path.relative_to(output)}")
    atomic_write(out / "sha256.txt", lambda path: path.write_text("\n".join(hashes) + "\n"))
    print(f"E4 wrote {len(files)} files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--input-results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(read_config(args.config), args.data_root, args.input_results_root, args.results_root)


if __name__ == "__main__":
    from scripts.e4_combine import main

    main()
