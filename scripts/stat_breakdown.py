"""Exploratory SECANT subtype and window sensitivity analysis of frozen P3 scores."""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import hc_measure as hc, p3_final as p3, stat_compare as stat
from src.run import window_steps
from src.scoring import fit_thresholds


OUT = stat.OUT / "breakdown"
FIGURES = stat.OUT / "figures"
STAT_MODELS = (*stat.NEW, stat.STAT_HYBRID)
DEEP_MODELS = (*stat.DL, stat.HYBRID)
MODELS = (*STAT_MODELS, *DEEP_MODELS, *stat.REFERENCE)
KEYS = {key: kind for kind, keys in hc.SUBTYPES.items() for key in keys}


def pr_frames(data, models):
    rows = list(p3.pair_rows(data, models))
    return {model: pd.DataFrame([dict(row, **{"PR-AUC": scores[i]}) for row, scores in rows])
            for i, model in enumerate(models)}


def sensitivity(data, chosen):
    rows, selected = [], {}
    for model in stat.NEW:
        for horizon in stat.GRID:
            print(f"Scoring {model} at {horizon}", flush=True)
            stat.add_detector(data, model, horizon)
            frames = pr_frames(data, (model,))
            for rq, kind in stat.TYPES.items():
                scores = p3.reduce_aligned_frames(frames, (model,), rq)
                estimate = p3.estimate(scores)
                rows.append(dict(model=model, window=horizon, scope=kind,
                                 pr_auc=estimate["value"], sources=estimate["sources"]))
            if horizon == chosen[model]:
                selected[model] = frames[model]
                selected_scores = {sid: data.scores[sid, model, hc.SEEDS[0]] for sid in data.inputs}
        for sid, score in selected_scores.items():
            data.scores[sid, model, hc.SEEDS[0]] = score
    table = pd.DataFrame(rows).pivot(index=["model", "window"], columns="scope", values="pr_auc")
    if table.isna().any().any():
        raise ValueError("Missing PR-AUC in the window grid")
    table["mean"] = table[list(stat.TYPES.values())].mean(axis=1)
    comparisons = []
    for model in stat.NEW:
        candidates = table.loc[model].reindex(stat.GRID)
        for scope, scores in candidates.items():
            best = scores.idxmax()
            dev_score, best_score = scores.loc[chosen[model]], scores.loc[best]
            comparisons.append(dict(model=model, scope=scope, dev_window=chosen[model],
                                    best_eval_window=best, dev_window_pr_auc=float(dev_score),
                                    best_eval_pr_auc=float(best_score), loss=float(best_score - dev_score)))
    return rows, comparisons, selected


def subtype_estimates(frame, metric):
    # Use the same unit hierarchy as P3 before the source bootstrap.
    grouped = frame.groupby(["key", "source", "seed"])[metric].mean().dropna()
    source_values = grouped.groupby(level=["key", "source"]).mean()
    estimates = {}
    for key in KEYS:
        if key not in source_values.index.get_level_values("key"):
            estimates[key] = p3.estimate(np.empty((0, 1, 1)))
            continue
        values = source_values.loc[key].to_numpy()
        estimates[key] = p3.estimate(values[:, None, None])
    return estimates


def breakdown(data, pr):
    points = p3.point_frames(data, 0)
    per_model = {}
    for model in MODELS:
        point = points[model][0]
        auc = subtype_estimates(pr[model], "PR-AUC")
        recall = subtype_estimates(point, "Event Recall")
        per_model[model] = (auc, recall, pr[model], point)

    rows = []
    for key, kind in KEYS.items():
        for model, (auc, recall, pr_frame, point) in per_model.items():
            scored = pr_frame.loc[(pr_frame.key == key) & pr_frame["PR-AUC"].notna()]
            eligible = point.loc[point.key == key]
            recalled = eligible.loc[eligible["Event Recall"].notna()]
            rows.append(dict(
                key=key, kind=kind, model=model,
                pr_auc=auc[key]["value"], pr_auc_ci95=auc[key]["ci95"], sources=auc[key]["sources"],
                event_recall=recall[key]["value"], event_recall_ci95=recall[key]["ci95"],
                recall_sources=recall[key]["sources"],
                pr_auc_series=int(scored.series_id.nunique()), recall_series=int(recalled.series_id.nunique()),
                events=int(eligible.drop_duplicates("series_id").events.sum()),
                recall_events=int(recalled.drop_duplicates("series_id").events.sum()),
                missing_thresholds=int((~eligible.threshold_fitted).sum()),
            ))
    return rows


def compare_families(rows):
    by_key = pd.DataFrame(rows).pivot(index="key", columns="model", values="pr_auc")
    contrasts = []
    for key in KEYS:
        stat_row, deep_row = by_key.loc[key, list(STAT_MODELS)], by_key.loc[key, list(DEEP_MODELS)]
        if stat_row.isna().any() or deep_row.isna().any():
            continue
        statistical, deep = stat_row.idxmax(), deep_row.idxmax()
        contrasts.append(dict(key=key, stat=statistical, deep=deep, stat_pr_auc=float(stat_row[statistical]),
                              deep_pr_auc=float(deep_row[deep]), difference=float(stat_row.max() - deep_row.max())))
    return sorted(contrasts, key=lambda row: -abs(row["difference"]))


def paired_details(data, contrast):
    models = (contrast["stat"], contrast["deep"])
    key = contrast["key"]
    frames = pr_frames(data, models)
    source_columns = []
    for model in models:
        selected = frames[model].loc[lambda frame: frame.key == key]
        source_columns.append(selected.groupby(["source", "seed"])["PR-AUC"].mean())
    paired = pd.concat(source_columns, axis=1).dropna().groupby(level="source").mean()
    if paired.empty:
        raise ValueError(f"No paired scores for {key}")
    estimate = p3.estimate(paired.to_numpy()[:, :, None])
    return dict(paired_difference=estimate["difference"], paired_ci95=estimate["ci95"],
                paired_sources=estimate["sources"])


def select_event(data, contrast):
    """Prefer a winner-only hit, then the largest difference in margins to alert."""
    models = (contrast["stat"], contrast["deep"])
    winner = 0 if contrast["difference"] > 0 else 1
    candidates = []
    for sid, (entry, series) in sorted(data.inputs.items()):
        if data.keys[sid] != contrast["key"]:
            continue
        post_window = window_steps("24h", float(entry["interval_minutes"]))
        seed = hc.SEEDS[0]
        raw = np.column_stack([data.scores[sid, model, p3.seed_for(model, seed)][1] for model in models])
        cutoff = list(fit_thresholds(pd.DataFrame(raw, columns=models), series, post_window=post_window).values())
        if any(value is None for value in cutoff):
            continue
        scales = np.maximum(np.abs(cutoff), np.finfo(float).eps)
        for event in data.events.get(sid, ()):
            event_scores = raw[event.start:event.stop]
            if series.splits[event.start] != "test" or not np.isfinite(event_scores).all():
                continue
            maxima = event_scores.max(axis=0)
            hits = maxima >= cutoff
            margins = (maxima - cutoff) / scales
            priority = (bool(hits[winner] and not hits[1 - winner]), float(margins[winner] - margins[1 - winner]))
            candidates.append((priority, sid, event, cutoff, maxima, hits))
    if not candidates:
        raise ValueError(f"No case with two fitted thresholds for {contrast['key']}")
    _, sid, event, cutoff, maxima, hits = max(candidates, key=lambda item: item[0])
    return sid, event, dict(series_id=sid, event_id=event.event_id, seed=hc.SEEDS[0], start=int(event.start),
                            stop=int(event.stop), cutoffs=dict(zip(models, cutoff)),
                            maxima=dict(zip(models, map(float, maxima))), hits=dict(zip(models, map(bool, hits))),
                            injection=json.loads(event.params))


def explain_scores(data, sid, event, detail):
    """Record what drives each plotted model's peak inside the labelled event."""
    entry, series = data.inputs[sid]
    diagnostics = {}
    hybrid_members = {stat.STAT_HYBRID: stat.NEW, stat.HYBRID: stat.fusion.COMPOSITIONS["mixed"]}
    for model in detail["maxima"]:
        seed = detail["seed"]
        window, raw = data.scores[sid, model, p3.seed_for(model, seed)]
        peak = event.start + int(np.argmax(raw[event.start:event.stop]))
        result = diagnostics[model] = dict(peak_index=peak, window_steps=int(window))
        if model in hybrid_members:
            normal_val = (series.splits == "val") & (series.labels == 0)
            contributions = {}
            for member in hybrid_members[model]:
                _, score = stat.fusion.component(data.scores, sid, member, seed)
                contributions[member] = float(2 * stat.fusion.neg_log_p(score, normal_val)[peak])
            result["fisher_contributions"] = contributions
        elif model == "rolling_stats":
            values = np.asarray(series.values, dtype=float)
            end = peak + 1
            reference = int(entry.get("period_daily") or window_steps("24h", float(entry["interval_minutes"])))
            recent, prior = values[end - window:end], values[end - window - reference:end - window]
            recent_std = max(float(recent.std()), stat._floor(series))
            prior_std = max(float(prior.std()), stat._floor(series))
            result.update(recent_std=recent_std, reference_std=prior_std,
                          level_term=float(abs(recent.mean() - prior.mean()) / prior_std),
                          dispersion_term=float(abs(np.log(recent_std / prior_std))))
    return diagnostics


def case_figure(data, contrast, sid, event, detail):
    import matplotlib.pyplot as plt

    entry, series = data.inputs[sid]
    interval = float(entry["interval_minutes"])
    duration = event.stop - event.start
    margin = int(max(window_steps("2h", interval), duration // 2))
    indices = np.arange(max(0, event.start - margin), min(len(series.values), event.stop + margin))
    time = (indices - event.start) * interval / 60
    step_hours = interval / 60
    edges = np.r_[time - step_hours / 2, time[-1] + step_hours / 2]
    path = FIGURES / (contrast["key"].replace(":", "_") + ".png")
    fig, (values, labels, stat_ax, deep_ax) = plt.subplots(
        4, 1, figsize=(10, 7), sharex=True, height_ratios=(2, 0.65, 1.6, 1.6), layout="constrained"
    )
    values.plot(time, series.frame.value.to_numpy()[indices], color="#233649", marker=".", markersize=3)
    values.set_ylabel("Value")
    labels.stairs(series.labels[indices], edges, baseline=None, color="#8D3E24")
    labels.set(yticks=[0, 1], ylabel="Label", ylim=(-0.2, 1.2))
    for axis, model, color in zip((stat_ax, deep_ax), (contrast["stat"], contrast["deep"]), ("#176B70", "#5B4387")):
        _, raw = data.scores[sid, model, p3.seed_for(model, detail["seed"])]
        axis.plot(time, raw[indices], color=color, marker=".", markersize=3, label=model)
        axis.axhline(detail["cutoffs"][model], color="#344155", linestyle="--", label="Validation threshold")
        axis.set_ylabel("Score")
        axis.legend(loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0, frameon=False, ncols=2)
    for axis in (values, stat_ax, deep_ax):
        axis.axvspan(-step_hours / 2, (duration - 0.5) * step_hours, color="#EBA174", alpha=0.25)
        axis.grid(axis="y", alpha=0.2)
    values.set_title(f"{contrast['key']} | {entry['source']} | event {event.event_id}", loc="left")
    deep_ax.set_xlabel("Hours from event start")
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path.relative_to(ROOT).as_posix()


def write_json(name, rows):
    (OUT / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    hc.require_access(p3.SYNTH)
    if not p3.check_lock()["ok"]:
        raise ValueError("synth_eval2 does not match the P3 lock")
    chosen = json.loads((stat.OUT / "dev_window_choice.json").read_text())["chosen"]
    if set(chosen) != set(stat.NEW) or any(horizon not in stat.GRID for horizon in chosen.values()):
        raise ValueError(f"Unexpected development windows: {chosen}")
    matplotlib.use("Agg")
    p3.STATISTICAL = (*p3.STATISTICAL, *stat.NEW)
    hc.BASELINES = (*hc.BASELINES, *stat.NEW)
    p3.SCORERS = MODELS
    data = stat.load(p3.SYNTH)
    print(f"Loaded {len(data.inputs)} eligible series", flush=True)
    rows, window_comparisons, pr = sensitivity(data, chosen)
    stat.add_stat_hybrid(data)
    pr.update({model: pr_frames(data, (model,))[model] for model in MODELS if model not in pr})

    print("Estimating subtype PR-AUC and event recall", flush=True)
    subtype_rows = breakdown(data, pr)
    contrasts = compare_families(subtype_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    cases = []
    for contrast in contrasts[:2]:
        sid, event, detail = select_event(data, contrast)
        detail["peak_diagnostics"] = explain_scores(data, sid, event, detail)
        detail["figure"] = case_figure(data, contrast, sid, event, detail)
        cases.append(dict(contrast, **paired_details(data, contrast), **detail))

    write_json("subtypes.json", subtype_rows)
    write_json("window_sensitivity.json", rows)
    write_json("window_comparisons.json", window_comparisons)
    write_json("subtype_contrasts.json", contrasts)
    write_json("cases.json", cases)


if __name__ == "__main__":
    main()
