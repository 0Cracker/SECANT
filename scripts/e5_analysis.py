"""Diagnose E5 failures from frozen data, scores and validation thresholds."""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from scripts.e4_combine import development_selection, eligible_inputs, normalize
from scripts.evaluate import alert_regions, exact_echo_regions, model_records, read_events, short_normal_excursions
from src.models import LEARNED_MODELS
from src.run import model_spec, read_config, window_steps

SEEDS = (0, 1, 2)
CONTEXT = ("calendar_median", "lstm", "context_lstm", "context_lstm_calendar", "context_lstm_lags")
LEARNED = (*LEARNED_MODELS, "context_lstm_calendar", "context_lstm_lags")
AMPLITUDE = ("lstm", "lstm_ae", "mlp_ae", "segment_statistics")
KEYS = ["series_id", "event_id", "anomaly_type", "subtype", "start", "stop"]
COLORS = ("#176471", "#bb522d", "#62529b", "#2865bc", "#8e385e", "#686a49")
AP_COLUMNS = ["rank_ap", "top_tie_ap", "all_ties_ap", "max_ap"]


def write(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.12g")


def quantiles(values, prefix):
    finite = np.asarray(values)
    finite = finite[np.isfinite(finite)]
    estimates = np.quantile(finite, [.1, .25, .5, .75, .9]) if len(finite) else [np.nan] * 5
    return {f"{prefix}_{name}": value for name, value in zip(("p10", "p25", "p50", "p75", "p90"), estimates)}


def rate(hits, count):
    return hits / count if count else np.nan


def ap(y, s):
    return average_precision_score(y, s) if y.any() else np.nan


def run_seeds(model):
    return SEEDS if model in LEARNED else SEEDS[:1]


class Dataset:
    def __init__(self, name, specs, thresholds):
        self.name = name
        self.specs = specs
        self.folder = ROOT / "data/eval" / name
        self.inputs = eligible_inputs(self.folder)
        self.events = read_events(self.folder)
        self.raw = defaultdict(dict)
        for model, horizon in specs.items():
            _, _, _, latent, horizons = model_spec(model, (horizon,))
            for sid, _, window, seed, raw in model_records(
                    name, model, horizons, latent, run_seeds(model), ROOT / "results", self.inputs):
                self.raw[sid][model, seed] = window, raw
        selected = thresholds[thresholds.dataset.eq(name) & thresholds.aggregation.eq("point")]
        key = "horizon" if "horizon" in selected else "window"
        self.thresholds = selected.set_index(["series_id", "model", key, "seed"]).threshold

    def score(self, sid, model, seed):
        return self.raw[sid][model, seed if model in LEARNED else 0][1]

    def boundary(self, sid, model, seed):
        seed = seed if model in LEARNED else 0
        key = self.specs[model] if "horizon" in self.thresholds.index.names else self.raw[sid][model, seed][0]
        return self.thresholds.loc[sid, model, key, seed]

    def test_events(self, sid):
        series = self.inputs[sid][1]
        return [event for event in self.events.get(sid, ()) if
                series.splits[event.start] == series.splits[event.stop - 1] == "test"]


def setup_plots():
    system_fonts = (Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
                    Path("/System/Library/Fonts/Supplemental/AppleGothic.ttf"))
    for path in system_fonts:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(path)).get_name()
            break
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK KR", "NanumGothic", "DejaVu Sans"]
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})


def save_figure(fig, folder, name, caption):
    fig.text(.02, .01, caption, fontsize=10, color="#333333")
    fig.tight_layout(rect=(0, .035, 1, .96))
    fig.savefig(folder / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)


def event_figure(data, sid, event, seed, models, folder, name, caption, controls=None, *, view=None):
    entry, series = data.inputs[sid]
    interval = float(entry["interval_minutes"])
    pad = max(6, round(120 / interval))
    low, high = view or (max(0, event.start - pad), min(len(series.values), event.stop + pad))
    x = (np.arange(low, high) - event.start) * interval / 60
    half_step = interval / 120
    extent = (event.stop - event.start) * interval / 60 - half_step
    fig, axes = plt.subplots(len(models) + 1, 1, figsize=(10, 2 + 1.25 * (len(models) + 1)), sharex=True)
    fig.suptitle(f"{sid} · 사건 {event.event_id} · seed {seed}", fontweight="bold")
    axes[0].plot(x, series.frame.value.iloc[low:high], color="#243449", label="관측값")
    value_unit = "CPU 사용률 (%)" if "cpu_utilization_" in sid or sid.startswith("aws_") else "관측값 (원자료 단위)"
    if sid.startswith("nyc_taxi"):
        value_unit = "택시 승차 건수"
    axes[0].set_ylabel(value_unit)
    for ax, model, color in zip(axes[1:], models, COLORS, strict=False):
        raw = data.score(sid, model, seed)
        threshold = data.boundary(sid, model, seed)
        ax.plot(x, raw[low:high], color=color, label=model)
        if controls is not None:
            ax.plot(x, controls[model][low:high], color="#666666", linestyle=":", label="같은 시각 정상 중앙값")
        if np.isfinite(threshold):
            ax.axhline(threshold, color="#a44521", linestyle="--", lw=1, label="경보 임계값")
        ax.set_ylabel("원점수 (무차원)")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4))
    for ax in axes:
        ax.axvspan(-half_step, extent, color="#dc922b", alpha=.18, label="라벨 사건" if ax is axes[0] else None)
        ax.legend(loc="upper right", fontsize=8, framealpha=.92, ncol=3)
        ax.grid(axis="y", alpha=.18)
    axes[-1].set_xlabel("사건 시작 기준 시간 (시간)")
    save_figure(fig, folder, name, caption)


def same_clock_reference(series, raw):
    test_normal = (series.splits == "test") & (series.labels == 0) & np.isfinite(raw)
    ts = series.timestamps
    clock = ts.hour * 60 + ts.minute
    weekly = ts.day_of_week * 1440 + clock
    exact = pd.Series(raw[test_normal], index=weekly[test_normal]).groupby(level=0).median().reindex(weekly)
    daily = pd.Series(raw[test_normal], index=clock[test_normal]).groupby(level=0).median().reindex(clock)
    return exact.fillna(pd.Series(daily.to_numpy(), index=weekly)).to_numpy(), np.isfinite(exact.to_numpy())


def amplitude(data, tables, figs):
    rows, cases = [], []
    for sid, (entry, series) in data.inputs.items():
        events = [event for event in data.test_events(sid) if event.subtype == "amplitude_reduction"]
        if not events:
            continue
        for seed in SEEDS:
            controls = {}
            for model in AMPLITUDE:
                raw = data.score(sid, model, seed)
                control, exact = same_clock_reference(series, raw)
                controls[model] = control
                if seed not in run_seeds(model):
                    continue
                for event in events:
                    ids = np.arange(event.start, event.stop)
                    taper = round(json.loads(event.params)["taper_hours"] * 60 / entry["interval_minutes"])
                    interior = (ids >= event.start + taper) & (ids < event.stop - taper)
                    for i, j in enumerate(ids):
                        rows.append(dict(source=entry["source"], series_id=sid, event_id=event.event_id,
                                         seed=seed, model=model, offset=i, interior=interior[i],
                                         weekly_match=exact[j], raw=raw[j], normal_median=control[j]))
            for event in events:
                span = slice(event.start, event.stop)
                if seed == 0:
                    shares = []
                    for model in ("lstm_ae", "mlp_ae"):
                        diff = data.score(sid, model, seed)[span] - controls[model][span]
                        finite = diff[np.isfinite(diff)]
                        shares.append(rate((finite < 0).sum(), len(finite)))
                    cases.append((sid, event, controls, *shares))
    frame = pd.DataFrame(rows)
    write(frame, tables / "h1_matched_points.csv")
    matched = frame.dropna(subset=["raw", "normal_median"]).assign(
        lower=lambda df: df.raw.lt(df.normal_median), equal=lambda df: df.raw.eq(df.normal_median))
    summaries = []
    for (source, model), group in matched.groupby(["source", "model"]):
        for region, chunk in (("all", group), ("interior", group[group.interior]),
                              ("taper", group[~group.interior]), ("same_weekday_only", group[group.weekly_match])):
            summaries.append(dict(source=source, model=model, region=region, points=len(chunk),
                                  share_lower=chunk.lower.mean(), share_equal=chunk.equal.mean(),
                                  **quantiles(chunk.raw, "raw"), **quantiles(chunk.normal_median, "normal")))
    summary = pd.DataFrame(summaries)
    write(summary, tables / "h1_source_distributions.csv")
    overall = []
    for region, group in (("all", matched), ("interior", matched[matched.interior]),
                          ("taper", matched[~matched.interior]), ("same_weekday_only", matched[matched.weekly_match])):
        for model, chunk in group.groupby("model"):
            overall.append(dict(region=region, model=model, points=len(chunk), sources=chunk.source.nunique(),
                                weekly_matches=int(chunk.weekly_match.sum()), lower=int(chunk.lower.sum()),
                                equal=int(chunk.equal.sum()), share_lower=chunk.lower.mean(),
                                source_mean_lower=chunk.groupby("source").lower.mean().mean()))
    write(pd.DataFrame(overall), tables / "h1_summary.csv")
    well_covered = [case for case in cases if np.isfinite(case[3:]).all()]
    clear = max(well_covered, key=lambda case: min(case[3:5]))
    contrary = min((case for case in well_covered if case[0] != clear[0]), key=lambda case: max(case[3:5]))
    selected = []
    for slot, case in (("h1_high_below", clear), ("h1_low_below", contrary)):
        sid, event, controls, lstm_ae, mlp_ae = case
        selected.append(dict(figure=slot, series_id=sid, event_id=event.event_id,
                             lstm_ae_below=lstm_ae, mlp_ae_below=mlp_ae))
        event_figure(data, sid, event, 0, AMPLITUDE, figs, slot,
                     "주황 사건에서 복원 점수선과 같은 시각의 정상 점수 중앙값(회색 점선)을 비교한다.", controls)
    write(pd.DataFrame(selected), tables / "h1_cases.csv")


def lexicographic(rank, z, *, top_only):
    secondary = np.where(rank == 1, z, 0.0) if top_only else z
    return np.unique(np.column_stack([rank, secondary]), axis=0, return_inverse=True)[1].ravel()


def hybrid_arrays(data, sid, members, seed):
    series = data.inputs[sid][1]
    normal_val = (series.splits == "val") & (series.labels == 0)
    raw = [data.score(sid, model, seed) for model in members]
    return tuple(np.max([normalize(scores, normal_val, method) for scores in raw], axis=0)
                 for method in ("rank", "max"))


def rank_ties(data, compositions, tables):
    counts, points_ap = [], []
    for name, members in compositions.items():
        seeds = SEEDS if any(model in LEARNED_MODELS for model in members) else SEEDS[:1]
        for sid, (entry, series) in data.inputs.items():
            point = np.zeros(len(series.labels), dtype=bool)
            for event in data.test_events(sid):
                if event.anomaly_type == "Point":
                    point[event.start:event.stop] = True
            for seed in seeds:
                rank, z = hybrid_arrays(data, sid, members, seed)
                test = (series.splits == "test") & np.isfinite(rank) & np.isfinite(z)
                for group, mask in (("normal", series.labels == 0), ("any_anomaly", series.labels == 1),
                                    ("point_anomaly", point), ("nonpoint_anomaly", (series.labels == 1) & ~point),
                                    ("point_scope_normal", (series.labels == 0) & point.any())):
                    in_group = test & mask
                    counts.append(dict(composition=name, source=entry["source"], series_id=sid, seed=seed,
                                       label_group=group, test_points=int(in_group.sum()),
                                       saturated=int((in_group & (rank == 1)).sum())))
                if not (test & point).any():
                    continue
                keep = test & ((series.labels == 0) | point)
                y, r, std = point[keep], rank[keep], z[keep]
                points_ap.append(dict(composition=name, source=entry["source"], series_id=sid, seed=seed,
                                      rank_ap=ap(y, r), top_tie_ap=ap(y, lexicographic(r, std, top_only=True)),
                                      all_ties_ap=ap(y, lexicographic(r, std, top_only=False)), max_ap=ap(y, std)))
    count_df = pd.DataFrame(counts)
    write(count_df, tables / "h2_saturation_by_series.csv")
    sums = count_df.groupby(["composition", "label_group"], as_index=False)[["test_points", "saturated"]].sum()
    totals = sums[sums.label_group.isin(["normal", "any_anomaly"])].groupby("composition", as_index=False)[
        ["test_points", "saturated"]].sum().assign(label_group="all")
    sums = pd.concat([sums, totals], ignore_index=True)
    write(sums.assign(fraction=sums.saturated / sums.test_points), tables / "h2_saturation.csv")
    scores = pd.DataFrame(points_ap)
    write(scores, tables / "h2_ap_by_series.csv")
    macro = scores.groupby(["composition", "source"])[AP_COLUMNS].mean().groupby(level=0).mean().reset_index()
    write(macro, tables / "h2_point_ap.csv")
    old = pd.read_csv(ROOT / "results/tables/e4/summary.csv")
    old = old.query("dataset == 'synth_eval' and aggregation == 'point' and interval == 'all' "
                    "and scope == 'type:Point' and metric == 'PR-AUC'").set_index("model").estimate
    for row in macro.itertuples(index=False):
        if not np.allclose([row.rank_ap, row.max_ap], old.loc[[f"{row.composition}/rank", f"{row.composition}/max"]],
                           atol=1e-12, rtol=0):
            raise ValueError(f"E4 Point PR-AUC reproduction failed for {row.composition}")


def echo(data, dev_tables, tables, figs):
    rows = []
    for sid, (entry, series) in data.inputs.items():
        events = data.test_events(sid)
        approximate = alert_regions(series, events, window_steps("24h", entry["interval_minutes"]))
        regions = {**{k: approximate[k] for k in ("echo_1d", "echo_7d", "elsewhere")},
                   **exact_echo_regions(series, events)}
        for model in CONTEXT:
            for seed in run_seeds(model):
                raw = data.score(sid, model, seed)
                threshold = data.boundary(sid, model, seed)
                if not np.isfinite(threshold):
                    continue
                test = (series.splits == "test") & np.isfinite(raw)
                for region, mask in regions.items():
                    covered = test & mask
                    rows.append(dict(source=entry["source"], series_id=sid, model=model, seed=seed,
                                     region=region, points=int(covered.sum()),
                                     alerts=int((covered & (raw >= threshold)).sum())))
    per_series = pd.DataFrame(rows)
    reference = pd.read_csv(ROOT / "results/tables/e3/echo_regions.csv").query(
        "dataset == 'synth_eval' and aggregation == 'point' and model in @CONTEXT")
    reference = reference[reference.region.isin(["echo_1d", "echo_7d", "elsewhere"])]
    join_on = ["series_id", "model", "seed", "region"]
    overlap = per_series.merge(reference, on=join_on, suffixes=("", "_old"), validate="one_to_one")
    if len(overlap) != len(reference) or not all(overlap[key].eq(overlap[f"{key}_old"]).all()
                                               for key in ("points", "alerts")):
        mismatched = overlap[overlap.points.ne(overlap.points_old) | overlap.alerts.ne(overlap.alerts_old)]
        cols = join_on + ["points", "points_old", "alerts", "alerts_old"]
        raise ValueError(f"E3 echo mask reproduction failed ({len(overlap)}/{len(reference)} rows): "
                         f"{mismatched[cols].head().to_dict('records')}")
    write(per_series, tables / "h3_echo_by_series.csv")
    summary = per_series.groupby(["model", "seed", "region"], as_index=False)[["points", "alerts"]].sum()
    write(summary.assign(fpr=summary.alerts / summary.points), tables / "h3_echo_by_seed.csv")

    diagnostics = []
    for horizon in ("12h", "24h"):
        dev = Dataset("synth_dev", {"context_lstm": horizon, "lstm": horizon}, dev_tables)
        sids = sorted(sid for sid in dev.inputs if sid.startswith("nyc_taxi__global_spike__"))
        for sid in sids:
            _, series = dev.inputs[sid]
            for event in dev.test_events(sid):
                origin = series.timestamps[event.start]
                for days in (1, 7):
                    row = series.timestamps.get_indexer([origin + pd.Timedelta(days=days)])[0]
                    if row < 0 or series.splits[row] != "test" or series.labels[row]:
                        continue
                    for model in ("context_lstm", "lstm"):
                        cutoffs = [dev.boundary(sid, model, seed) for seed in SEEDS]
                        for seed in SEEDS:
                            raw = dev.score(sid, model, seed)
                            score, threshold = raw[row], cutoffs[seed]
                            diagnostics.append(dict(horizon=horizon, series_id=sid, model=model,
                                                    event_id=event.event_id, seed=seed, lag_days=days, row=row,
                                                    event_value=series.frame.value.iat[event.start],
                                                    echo_value=series.frame.value.iat[row],
                                                    score=score, threshold=threshold, alert=score >= threshold,
                                                    all_cutoffs_alert=int(sum(score >= t for t in cutoffs)),
                                                    ratio=rate(score, threshold)))
        if horizon == "12h":
            echo_figure(dev, sids[0], dev.test_events(sids[0])[0], figs)
    diagnostic = pd.DataFrame(diagnostics)
    old = pd.read_csv(ROOT / "results/tables/e0/echo_regions.csv").query(
        "aggregation == 'point' and horizon in ['12h', '24h'] and model in ['context_lstm', 'lstm']")
    old = old[old.series_id.str.startswith("nyc_taxi__global_spike__") & old.region.isin(
        ["echo_exact_1d", "echo_exact_7d"])]
    keys = ["horizon", "series_id", "model", "seed", "lag_days"]
    old = old.assign(lag_days=old.region.str.extract(r"(\d+)d")[0].astype(int)).set_index(keys).sort_index()
    new = diagnostic.groupby(keys).alert.agg(points="size", alerts="sum").sort_index()
    if not old.index.equals(new.index) or not np.array_equal(old[["points", "alerts"]].to_numpy(), new.to_numpy()):
        raise ValueError("E0 taxi exact echo reproduction failed")
    write(diagnostic, tables / "h3_e0_exact_points.csv")
    seed_summary = diagnostic.groupby(["horizon", "model", "seed", "lag_days"], as_index=False).agg(
        points=("alert", "size"), alerts=("alert", "sum"), score_median=("score", "median"),
        threshold_median=("threshold", "median"), score_to_threshold_p10=("ratio", lambda v: v.quantile(.1)),
        score_to_threshold_median=("ratio", "median"), score_to_threshold_p90=("ratio", lambda v: v.quantile(.9)),
        alerts_every_cutoff=("all_cutoffs_alert", lambda v: v.eq(len(SEEDS)).sum()),
        alerts_no_cutoff=("all_cutoffs_alert", lambda v: v.eq(0).sum()))
    write(seed_summary, tables / "h3_e0_exact_by_seed.csv")


def echo_figure(data, sid, event, folder):
    entry, series = data.inputs[sid]
    interval = float(entry["interval_minutes"])
    times = series.timestamps
    origin = times[event.start]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey="row")
    fig.suptitle("택시 Point 사건과 정확히 1일·1주 뒤의 Context LSTM", fontweight="bold")
    for col, (days, title) in enumerate(zip((0, 1, 7), ("원 사건", "1일 뒤", "1주 뒤"))):
        row = times.get_indexer([origin + pd.Timedelta(days=days)])[0]
        indexes = np.arange(row - 6, row + 7)
        x = (indexes - row) * interval / 60
        axes[0, col].set_title(title)
        axes[0, col].plot(x, series.frame.value.iloc[indexes], color="#243449", label="관측값")
        for seed in SEEDS:
            raw = data.score(sid, "context_lstm", seed)
            cut = data.boundary(sid, "context_lstm", seed)
            axes[1, col].plot(x, raw[indexes] / cut, color=COLORS[seed], label=f"seed {seed}")
        axes[1, col].axhline(1, ls="--", color="#a44521", label="경보 경계")
        axes[1, col].set_yscale("symlog", linthresh=.1)
        axes[1, col].yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        for ax in axes[:, col]:
            other_events = [case for case in data.test_events(sid) if case.event_id != event.event_id
                            and case.start <= indexes[-1] and case.stop > indexes[0]]
            for position, case in enumerate(other_events):
                ax.axvspan((case.start - row - .5) * interval / 60, (case.stop - row - .5) * interval / 60,
                           color="#776793", alpha=.16, label="다른 라벨 사건" if position == 0 else None)
            ax.axvspan(-interval / 120, interval / 120, color="#dc922b", alpha=.19,
                       label="원 사건" if days == 0 else "지연 입력에 재등장")
            ax.legend(loc="upper right", fontsize=8)
            ax.grid(axis="y", alpha=.2)
        axes[1, col].set_xlabel("각 기준 시각과의 거리 (시간)")
    axes[0, 0].set_ylabel("택시 승차 건수")
    axes[1, 0].set_ylabel("원점수 / 임계값 (배, 로그 눈금)")
    save_figure(fig, folder, "h3_taxi_echo",
                "가운데와 오른쪽의 주황 시점에서 원래 급등이 과거값으로 들어오며, 경보를 넘는 seed가 달라진다.")


def marker_points(data, sid):
    original = pd.read_csv(data.folder / "series" / f"{sid}.csv", usecols=["label_point"])
    return original.label_point.to_numpy(dtype=bool)


def real_event_coverage(data, tables, figs):
    event_rows, point_rows, outside_rows, lengths, window_trials = [], [], [], [], []
    for dataset in data:
        for sid, (entry, series) in dataset.inputs.items():
            events = dataset.test_events(sid)
            test = series.splits == "test"
            markers = test & marker_points(dataset, sid) if dataset.name == "real_nab" else None
            covered = np.zeros(len(test), dtype=bool)
            for event in events:
                covered[event.start:event.stop] = True
                rows = event.stop - event.start
                duration = (series.timestamps[event.stop - 1] - series.timestamps[event.start]).total_seconds() / 60
                lengths.append(dict(dataset=dataset.name, **{key: getattr(event, key) for key in KEYS},
                                    points=rows, minutes=duration + entry["interval_minutes"],
                                    test_markers=int(markers[event.start:event.stop].sum()) if markers is not None else None))
            if markers is not None:
                for idx in np.flatnonzero(markers & ~covered):
                    outside_rows.append(dict(series_id=sid, row=idx, timestamp=series.timestamps[idx],
                                             official_label=series.labels[idx]))
            for model in dataset.specs:
                for seed in SEEDS:
                    raw = dataset.score(sid, model, seed)
                    threshold = dataset.boundary(sid, model, seed)
                    finite = np.isfinite(raw)
                    evaluable = np.isfinite(threshold)
                    alerted = finite & (raw >= threshold)
                    for event in events:
                        span = slice(event.start, event.stop)
                        count = finite[span].sum()
                        hits = alerted[span].sum() if evaluable else np.nan
                        event_rows.append(dict(dataset=dataset.name, **{key: getattr(event, key) for key in KEYS},
                                               model=model, seed=seed, threshold=threshold, finite_points=count,
                                               alert_points=hits, detected=int(hits > 0) if evaluable else np.nan,
                                               within_recall=rate(hits, count)))
                        if markers is not None and evaluable:
                            centers = np.flatnonzero(markers[span]) + event.start
                            if len(centers):
                                offsets = np.arange(event.start, event.stop)
                                distance = np.abs(offsets[:, None] - centers).min(axis=1)
                                for radius in (0, 1, 5, 20, np.inf):
                                    keep = distance <= radius
                                    window_trials.append(dict(series_id=sid, event_id=event.event_id,
                                                              model=model, seed=seed, radius_steps=radius,
                                                              points=int(keep.sum()),
                                                              detected=int(alerted[span][keep].any())))
                    if markers is not None:
                        for group, group_mask in (("all_test", test), ("inside_e4_events", covered),
                                                  ("outside_e4_events", test & ~covered)):
                            mask = markers & group_mask & finite
                            point_rows.append(dict(series_id=sid, model=model, seed=seed, group=group,
                                                   markers=int(mask.sum()),
                                                   alerts=int((alerted & mask).sum()) if evaluable else np.nan))
    length_df = pd.DataFrame(lengths)
    write(length_df, tables / "h4_event_lengths.csv")
    length_summary = []
    for dataset, group in length_df.groupby("dataset"):
        for scope, chunk in [("all", group), *group.groupby("anomaly_type")]:
            length_summary.append(dict(dataset=dataset, scope=scope, events=len(chunk),
                                       **quantiles(chunk.points, "length_points"), max_points=chunk.points.max(),
                                       **quantiles(chunk.minutes, "length_minutes"), max_minutes=chunk.minutes.max()))
    write(pd.DataFrame(length_summary), tables / "h4_lengths_summary.csv")

    per_event = pd.DataFrame(event_rows)
    write(per_event, tables / "h4_event_coverage.csv")
    summaries = []
    for (dataset, model), group in per_event.groupby(["dataset", "model"]):
        for scope, chunk in [("all", group), *group.groupby("anomaly_type")]:
            eligible = chunk.dropna(subset=["detected"])
            summaries.append(dict(dataset=dataset, model=model, scope=scope, trials=len(chunk),
                                  eligible=len(eligible), detected=int(eligible.detected.sum()),
                                  event_recall=eligible.detected.mean(), mean_within_recall=eligible.within_recall.mean(),
                                  one_alert=int(eligible.alert_points.eq(1).sum()),
                                  **quantiles(eligible.within_recall, "within_recall")))
    coverage = pd.DataFrame(summaries)
    write(coverage, tables / "h4_coverage_summary.csv")
    official = pd.read_csv(ROOT / "results/tables/e4/event_recall.csv").query(
        "scope == 'overall' and model != 'oracle' and dataset in ['real_microsoft', 'real_nab']")
    check = coverage.query("scope == 'all'").merge(official, on=["dataset", "model"], validate="one_to_one")
    if len(check) != len(official) or not np.allclose(check.event_recall, check.recall, atol=1e-12, rtol=0):
        raise ValueError("E4 real-data event recall reproduction failed")

    points = pd.DataFrame(point_rows)
    write(points, tables / "h4_nab_markers_by_series.csv")
    write(pd.DataFrame(outside_rows, columns=["series_id", "row", "timestamp", "official_label"]),
          tables / "h4_nab_markers_outside_e4_events.csv")
    marker_counts = points.groupby(["model", "group"], as_index=False)[["markers", "alerts"]].sum()
    write(marker_counts.assign(recall=marker_counts.alerts / marker_counts.markers), tables / "h4_nab_marker_summary.csv")
    window_trials = pd.DataFrame(window_trials)
    write(window_trials, tables / "h4_nab_window_sensitivity.csv")
    union = window_trials.groupby(["series_id", "event_id", "seed", "radius_steps"], as_index=False).agg(
        points=("points", "first"), detected=("detected", "max")).assign(model="oracle")
    windows = pd.concat([window_trials, union], ignore_index=True).groupby(["model", "radius_steps"], as_index=False).agg(
        trials=("detected", "size"), detected=("detected", "sum"), points=("points", "median"))
    write(windows.assign(recall=windows.detected / windows.trials), tables / "h4_nab_window_summary.csv")
    coverage_figure(length_df, per_event, figs)


def coverage_figure(lengths, events, folder):
    models = ["moving_average", "segment_statistics", "calendar_median", "lstm", "lstm_ae", "context_lstm"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, name in zip(axes, ("real_nab", "real_microsoft")):
        frame = events[(events.dataset == name) & events.within_recall.notna()]
        lengths_here = lengths.loc[lengths.dataset.eq(name), "points"]
        box = ax.boxplot([frame.loc[frame.model.eq(model), "within_recall"] * 100 for model in models],
                         tick_labels=models, patch_artist=True, medianprops={"color": "#a44521"})
        for patch in box["boxes"]:
            patch.set_facecolor("#bddbdc")
        reference = frame.groupby("model").detected.mean().reindex(models) * 100
        ax.scatter(np.arange(1, len(models) + 1), reference, marker="D", color="#62529b",
                   s=18, label="한 번 이상 경보가 난 사건 (%)", zorder=3)
        ax.set_title(f"{'NAB' if name == 'real_nab' else 'Microsoft'} · 사건 길이 중앙값 {lengths_here.median():g}시점")
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylabel("사건 내 경보 시점 비율 (%)")
        ax.set_ylim(-2, 105)
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="lower right", fontsize=8)
    save_figure(fig, folder, "h4_real_coverage",
                "상자 중앙선은 사건 안에서 실제로 경보가 난 비율의 중앙값이고, 마름모는 한 번만 울려도 성공으로 센 값이다.")


def event_case_metrics(data, models, tables, figs):
    detection = pd.read_csv(ROOT / "results/tables/e1_e3/event_detection_matrix.csv", dtype={"event_id": str})
    detection = detection[detection.dataset.eq(data.name)].set_index(["series_id", "event_id"])
    rows, evidence = [], []
    for sid, (entry, series) in data.inputs.items():
        for event in data.test_events(sid):
            span = slice(event.start, event.stop)
            params = json.loads(event.params)
            info = dict(source=entry["source"], **{key: getattr(event, key) for key in KEYS},
                        length=event.stop - event.start, strength=params.get("strength"),
                        taper_hours=params.get("taper_hours"))
            for seed in SEEDS:
                margins, hits = {}, {}
                for model in models:
                    raw = data.score(sid, model, seed)
                    cut = data.boundary(sid, model, seed)
                    peak = np.nanmax(raw[span])
                    margins[model] = rate(peak, cut)
                    hits[model] = int(peak >= cut)
                    old = f"{model}/{data.specs[model]}/seed{seed if model in LEARNED_MODELS else 0}/point"
                    if hits[model] != detection.loc[(sid, event.event_id), old]:
                        raise ValueError(f"E4 detection differs for {sid}/{event.event_id}/{model}/{seed}")
                    peak_row = event.start + np.nanargmax(raw[span])
                    evidence.append(dict(**info, seed=seed, model=model, peak=peak, cutoff=cut,
                                         peak_ratio=margins[model], peak_offset=int(peak_row - event.start),
                                         detected=hits[model]))
                rows.append(dict(**info, seed=seed, missed=int(not any(hits.values())), **hits))
    frame = pd.DataFrame(rows)
    details = pd.DataFrame(evidence)
    write(frame, tables / "missed_event_trials.csv")
    write(details, tables / "event_model_peaks.csv")
    event = frame.groupby(["source", *KEYS, "length", "strength", "taper_hours"],
                          dropna=False, as_index=False).missed.sum().rename(columns={"missed": "missed_seeds"})
    write(event, tables / "missed_events.csv")
    summary = []
    for group_by in (["anomaly_type"], ["anomaly_type", "subtype"], ["source"],
                     ["anomaly_type", "subtype", "source"], ["subtype", "strength", "length"]):
        for group_key, group in event.groupby(group_by, dropna=False):
            summary.append(dict(grouping="/".join(group_by), **dict(zip(group_by, group_key)),
                                events=len(group), trials=len(group) * len(SEEDS),
                                missed_trials=group.missed_seeds.sum(), missed_any=int(group.missed_seeds.gt(0).sum()),
                                missed_all=int(group.missed_seeds.eq(len(SEEDS)).sum())))
    summary_df = pd.DataFrame(summary)
    write(summary_df.assign(miss_fraction=summary_df.missed_trials / summary_df.trials), tables / "missed_summary.csv")
    pair_rows = plot_exclusive(data, frame, details, figs)
    write(pair_rows, tables / "exclusive_cases.csv")
    missed_panels = []
    for subtype, subset in event[event.missed_seeds.gt(0)].groupby("subtype"):
        eligible = subset[subset.missed_seeds.eq(subset.missed_seeds.max())]
        candidate = details.merge(eligible[["series_id", "event_id"]], on=["series_id", "event_id"])
        trial_candidates = frame[frame.missed.eq(1)][["series_id", "event_id", "seed"]]
        candidate = candidate.merge(trial_candidates, on=["series_id", "event_id", "seed"])
        # Select a clear miss for each subtype, then show the three models closest to their cutoffs.
        peaks = candidate.groupby(["series_id", "event_id", "seed"]).peak_ratio.max()
        sid, eid, seed = peaks.idxmin()
        choices = candidate[(candidate.series_id == sid) & (candidate.event_id == eid) & (candidate.seed == seed)]
        choices = choices.sort_values(["peak_ratio", "model"], ascending=[False, True])
        target = find_event(data, sid, eid)
        name = f"missed_{subtype}"
        missed_panels.append(dict(figure=name, series_id=sid, event_id=eid, seed=seed, subtype=subtype,
                                  strength=json.loads(target.params).get("strength"),
                                  peak_ratio=peaks.loc[(sid, eid, seed)], models=",".join(choices.model[:3])))
        event_figure(data, sid, target, seed, choices.model[:3], figs, name,
                     "사건을 놓친 모델 중 임계값에 가장 가까웠던 세 모델도 주황 구간에서 기준선에 닿지 않는다.")
    write(pd.DataFrame(missed_panels), tables / "missed_cases.csv")


def find_event(data, sid, eid):
    return next(event for event in data.events[sid] if event.event_id == eid)


def plot_exclusive(data, frame, details, figs):
    paired = pd.read_csv(ROOT / "results/tables/e4/event_pairs.csv").query(
        "dataset == 'synth_eval' and scope == 'overall'").sort_values(
            ["one_only_fraction", "model_a", "model_b"], ascending=[False, True, True])
    pairs = [("calendar_median", "context_lstm"), ("rnn", "context_lstm"),
             tuple(paired[["model_a", "model_b"]].iloc[0])]
    peaks = details.pivot(index=["series_id", "event_id", "seed"], columns="model", values="peak_ratio")
    outcomes = frame.set_index(["series_id", "event_id", "seed"])
    rows = []
    for left, right in pairs:
        reference = paired[(paired.model_a == left) & (paired.model_b == right)].iloc[0]
        for a, b in ((left, right), (right, left)):
            one = outcomes[a].eq(1) & outcomes[b].eq(0)
            both_models = peaks.loc[one, [a, b]].dropna()
            # Favor reproducible wins, then the largest threshold margin on a shared log scale.
            stability = one.groupby(level=["series_id", "event_id"]).transform("sum")
            options = both_models.assign(stable=stability, separation=np.log1p(both_models[a]) - np.log1p(both_models[b]))
            sid, eid, seed = options.sort_values(["stable", "separation"], ascending=False).index[0]
            target = find_event(data, sid, eid)
            name = f"exclusive_{a}_over_{b}"
            rows.append(dict(figure=name, model_a=left, model_b=right, only_a_mean=reference.a_only,
                             only_b_mean=reference.b_only, only=a, missed=b, series_id=sid, event_id=eid,
                             seed=seed, subtype=target.subtype, only_peak_ratio=peaks.loc[(sid, eid, seed), a],
                             missed_peak_ratio=peaks.loc[(sid, eid, seed), b],
                             seeds_exclusive=int(stability.loc[(sid, eid, seed)])))
            event_figure(data, sid, target, seed, (a, b), figs, name,
                         f"주황 사건에서 {a}의 점수만 경보 임계값을 넘는다.")
    return pd.DataFrame(rows)


def level_shift_fpr(data, tables, figs):
    terms = ("ac20cd", "cc0c53", "e47b3b")
    plot_models = ("moving_average", "segment_statistics", "calendar_median", "lstm", "lstm_ae", "context_lstm")
    bins = (0, 2, 8, 24, 48, 96, 192, np.inf)
    rows, values = [], []
    for sid, (_, series) in data.inputs.items():
        if not sid.endswith(terms):
            continue
        test = series.splits == "test"
        raw_values = series.frame.value.to_numpy()
        for event in data.test_events(sid):
            if event.anomaly_type != "Collective":
                continue
            metadata = json.loads(event.params)
            timestamps = series.timestamps
            evidence = pd.Timestamp(metadata["evidence_start"])
            cutoff_time = timestamps[event.stop] if event.stop < len(timestamps) else timestamps[-1]
            hours = (timestamps - cutoff_time).total_seconds().to_numpy() / 3600
            evidence_hours = (evidence - cutoff_time).total_seconds() / 3600
            after_normal = test & (series.labels == 0)
            train_std = series.train_std
            prior = (timestamps >= evidence - pd.Timedelta(hours=8)) & (timestamps < evidence)
            for start, stop in zip(bins[:-1], bins[1:]):
                mask = (hours >= start) & (hours < stop) & after_normal
                values.append(dict(series_id=sid, event_id=event.event_id, bin_start_h=start, bin_stop_h=stop,
                                   evidence_timestamp=evidence, official_end_timestamp=cutoff_time,
                                   rows=int(mask.sum()), train_sigma=train_std,
                                   prior_value_median=np.median(raw_values[prior]) if prior.any() else np.nan,
                                   **quantiles(raw_values[mask], "value")))
                for model in data.specs:
                    for seed in run_seeds(model):
                        raw = data.score(sid, model, seed)
                        threshold = data.boundary(sid, model, seed)
                        covered = mask & np.isfinite(raw)
                        alerts = int((covered & (raw >= threshold)).sum()) if np.isfinite(threshold) else np.nan
                        rows.append(dict(series_id=sid, event_id=event.event_id, model=model, seed=seed,
                                         bin_start_h=start, bin_stop_h=stop, rows=int(covered.sum()),
                                         alerts=alerts, fpr=rate(alerts, covered.sum())))
            level_figure(sid, event, hours, raw_values, evidence_hours, rows, plot_models, figs)
    detail = pd.DataFrame(rows)
    write(detail, tables / "nab_level_shift_fpr_by_seed.csv")
    keys = ["series_id", "event_id", "model", "bin_start_h", "bin_stop_h"]
    summary = detail.groupby(keys, as_index=False).agg(rows=("rows", "sum"), alerts=("alerts", "sum"),
                                                        fpr=("fpr", "mean"))
    write(summary, tables / "nab_level_shift_fpr.csv")
    write(pd.DataFrame(values), tables / "nab_level_shift_values.csv")


def level_figure(sid, event, hours, values, evidence, rows, models, folder):
    view = (hours >= min(evidence - 8, -12)) & (hours <= 72)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    fig.suptitle(f"{sid} · 사건 {event.event_id} 종료 뒤 오탐", fontweight="bold")
    axes[0].plot(hours[view], values[view], color="#243449", label="CPU 사용률")
    event_start = hours[event.start]
    for ax in axes:
        ax.axvspan(event_start, 0, color="#dc922b", alpha=.18, label="공식 사건 창" if ax is axes[0] else None)
        ax.axvline(evidence, color="#62529b", linestyle=":", label="변화 근거 시작" if ax is axes[0] else None)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("CPU 사용률 (%)")
    axes[0].legend(loc="upper right", fontsize=8)
    frame = pd.DataFrame(rows)
    same = frame[(frame.series_id == sid) & (frame.event_id == event.event_id)]
    for model, color in zip(models, COLORS):
        chain = same[same.model.eq(model)].groupby("bin_start_h").fpr.mean()
        bin_end = same[same.model.eq(model)].groupby("bin_start_h").bin_stop_h.first()
        high = min(72, hours.max())
        chain = chain[chain.index < high]
        edges = np.r_[chain.index, min(bin_end.loc[chain.index[-1]], high)] if len(chain) else []
        if len(chain):
            axes[1].stairs(chain * 100, edges, baseline=None, label=model, color=color)
    axes[1].set_ylabel("라벨 정상 시점 오탐률 (%)")
    axes[1].set_xlabel("공식 사건 창 종료 기준 시간 (시간)")
    axes[1].legend(loc="upper right", fontsize=8, ncol=3)
    save_figure(fig, folder, f"level_{sid.rsplit('_', 1)[-1]}_{event.event_id}",
                "공식 창 종료(0시간) 뒤 관측 수준이 유지되는 동안 어느 모델의 경보가 남는지 확인한다.")


def normal_spikes(data, tables, figs):
    rows = []
    for suffix in ("24ae8d", "c6585a"):
        sid = f"ec2_cpu_utilization_{suffix}"
        entry, series = data.inputs[sid]
        values = series.frame.value
        threshold_value = values[(series.splits == "train") & (series.labels == 0)].quantile(.99)
        spikes = short_normal_excursions(series)["normal_short_spike"]
        normal_test = (series.splits == "test") & (series.labels == 0)
        test_rows = np.flatnonzero(series.splits == "test")
        pivot = np.flatnonzero(spikes & ~np.r_[False, spikes[:-1]])
        for model in data.specs:
            for seed in run_seeds(model):
                raw = data.score(sid, model, seed)
                threshold = data.boundary(sid, model, seed)
                for name, region in (("short_spike", spikes), ("other_normal", normal_test & ~spikes),
                                     ("all_normal", normal_test)):
                    mask = region & np.isfinite(raw)
                    alerts = int((mask & (raw >= threshold)).sum())
                    rows.append(dict(series_id=sid, model=model, seed=seed, region=name, points=int(mask.sum()),
                                     alerts=alerts, fpr=rate(alerts, mask.sum()), raw_value_threshold=threshold_value,
                                     short_spike_runs=len(pivot)))
        show = ("moving_average", "lstm", "context_lstm", "calendar_median")
        fig, axes = plt.subplots(1 + len(show), figsize=(12, 8), sharex=True)
        fig.suptitle(f"{sid} · 정상으로 라벨된 짧은 급등", fontweight="bold")
        x = (series.timestamps[test_rows] - series.timestamps[test_rows[0]]).total_seconds().to_numpy() / 3600
        axes[0].plot(x, values.iloc[test_rows], color="#243449", label="CPU 사용률")
        axes[0].axhline(threshold_value, ls="--", color="#999999", label="학습 정상값 99백분위")
        axes[0].set_ylabel("CPU 사용률 (%)")
        for ax, model, color in zip(axes[1:], show, COLORS):
            ax.plot(x, data.score(sid, model, 0)[test_rows], color=color, label=model)
            ax.axhline(data.boundary(sid, model, 0), ls="--", color="#a44521", label="경보 임계값")
            ax.set_ylabel("원점수 (무차원)")
        indexes = np.arange(len(spikes)) - test_rows[0]
        for ax in axes:
            for i, event in enumerate(data.test_events(sid)):
                ax.axvspan(x[indexes[event.start]], x[indexes[event.stop - 1]], color="#dc922b", alpha=.18,
                           label="공식 사건 창" if ax is axes[0] and i == 0 else None)
            for i, point in enumerate(pivot):
                ax.axvline(x[indexes[point]], color="#62529b", alpha=.45,
                           label="정상 짧은 급등" if ax is axes[0] and i == 0 else None)
            ax.legend(loc="upper right", fontsize=8, ncol=3)
        axes[-1].set_xlabel("시험 시작 기준 시간 (시간)")
        save_figure(fig, figs, f"spikes_{suffix}",
                    "보라색 선은 학습 정상값 상위 1%를 넘고 1~2시점에서 끝난 정상 급등의 시작이다.")
    detail = pd.DataFrame(rows)
    write(detail, tables / "nab_normal_spikes.csv")
    summary = detail.groupby(["series_id", "model", "region"], as_index=False)[["points", "alerts"]].sum()
    write(summary.assign(fpr=summary.alerts / summary.points), tables / "nab_normal_spikes_summary.csv")


def unclear_cases(datasets, tables, figs):
    records = []
    for data in datasets:
        for sid, (_, series) in data.inputs.items():
            for event in data.test_events(sid):
                if event.anomaly_type != "Unclear":
                    continue
                span = slice(event.start, event.stop)
                for model in data.specs:
                    for seed in run_seeds(model):
                        raw = data.score(sid, model, seed)
                        cut = data.boundary(sid, model, seed)
                        positive = raw[span][np.isfinite(raw[span])]
                        normal = raw[(series.splits == "test") & (series.labels == 0) & np.isfinite(raw)]
                        y = np.r_[np.ones(len(positive), dtype=bool), np.zeros(len(normal), dtype=bool)]
                        records.append(dict(dataset=data.name, **{key: getattr(event, key) for key in KEYS},
                                            seed=seed, model=model, event_points=len(positive), normal_points=len(normal),
                                            threshold=cut, positives_alerting=int((positive >= cut).sum()) if np.isfinite(cut) else np.nan,
                                            normal_alerting=int((normal >= cut).sum()) if np.isfinite(cut) else np.nan,
                                            pr_auc=ap(y, np.r_[positive, normal]), random_ap=y.mean(),
                                            **quantiles(positive, "event_raw"), **quantiles(normal, "normal_raw")))
                if sid.endswith("fe7f93"):
                    plot = ("moving_average", "calendar_median", "lstm", "context_lstm")
                    event_figure(data, sid, event, 0, plot, figs, f"fe7f93_{event.event_id}",
                                 "주황 공식 창과 앞뒤의 비슷한 피크에서 값과 경보를 비교한다.",
                                 view=(max(0, event.start - 150), min(len(series.values), event.stop + 150)))
    write(pd.DataFrame(records), tables / "unclear_distributions.csv")


def failed_injections(data, metrics, tables, figs):
    subtypes = ("day_profile_swap", "seasonal_removal")
    models = list(data.specs) + [model for model in CONTEXT if model not in data.specs]
    scope_names = {f"subtype:{kind}/{name}" for kind in ("Contextual", "Collective") for name in subtypes}
    frame = metrics[(metrics.dataset == data.name) & metrics.aggregation.eq("point") & metrics.scope.isin(scope_names)]
    matches = []
    for sid, (entry, _) in data.inputs.items():
        if not sid.endswith(subtypes):
            continue
        for model in models:
            horizon = data.specs.get(model, "24h")
            chosen = frame[frame.series_id.eq(sid) & frame.model.eq(model) & frame.horizon.eq(horizon)].copy()
            matches.append(chosen.assign(type_gate_passed=entry["type_gate_passed"],
                                         subtype=chosen.scope.str.rsplit("/", n=1).str[-1]))
    compare = pd.concat(matches, ignore_index=True)[
        ["subtype", "type_gate_passed", "source", "series_id", "events", "model", "seed", "horizon",
         "PR-AUC", "Event Recall", "Recall", "FPR"]]
    write(compare, tables / "injection_gate_by_seed.csv")
    group = ["subtype", "type_gate_passed", "model"]
    measures = ["PR-AUC", "Event Recall", "Recall", "FPR"]
    summary = compare.groupby(group + ["source"], as_index=False)[measures].mean()
    result = summary.groupby(group, as_index=False)[measures].mean()
    write(result, tables / "injection_gate_summary.csv")
    for subtype in subtypes:
        candidates = sorted(sid for sid, (entry, _) in data.inputs.items()
                            if sid.endswith(subtype) and not entry["type_gate_passed"])
        sid = candidates[0]
        model_set = ("persistence", "segment_statistics", "calendar_median", "lstm", "context_lstm")
        events = data.test_events(sid)
        event = max(events, key=lambda case: max(data.score(sid, "calendar_median", 0)[case.start:case.stop]))
        event_figure(data, sid, event, 0, model_set, figs, f"gate_{subtype}",
                     "사건 내부에서 달력·구간 점수와 직전값·예측 점수의 경보 시점을 비교한다.")


def ranking(data, compositions, tables, figs):
    source = pd.read_csv(ROOT / "results/tables/e4/pr_auc_by_source.csv").query("aggregation == 'point' and scope == 'overall'")
    old = pd.read_csv(ROOT / "results/tables/e4/dataset_ranks.csv").query("aggregation == 'point'").set_index("model")
    rank_table = source.groupby(["dataset", "model"])["PR-AUC"].mean().unstack("dataset")
    rows = []
    for sid, (_, series) in data.inputs.items():
        markers = marker_points(data, sid)
        if not (markers & (series.splits == "test")).any():
            continue
        val = (series.splits == "val") & (series.labels == 0)
        for seed in SEEDS:
            raw = {model: data.score(sid, model, seed) for model in data.specs}
            for group, members in compositions.items():
                scores = {method: [normalize(raw[model], val, method) for model in members]
                          for method in ("rank", "max")}
                raw[f"{group}/rank"] = np.max(scores["rank"], axis=0)
                raw[f"{group}/max"] = np.max(scores["max"], axis=0)
                raw[f"{group}/mean"] = np.mean(scores["max"], axis=0)
            for model, score in raw.items():
                valid = (series.splits == "test") & np.isfinite(score)
                for label_kind, labels in (("window", series.labels.astype(bool)), ("marker", markers)):
                    y = labels[valid]
                    rows.append(dict(series_id=sid, seed=seed, model=model, label_kind=label_kind,
                                     ap=ap(y, score[valid]), prevalence=y.mean()))
    labels = pd.DataFrame(rows)
    write(labels, tables / "rank_nab_label_sensitivity_by_series.csv")
    label_means = labels.groupby(["model", "label_kind"]).ap.mean().unstack("label_kind")
    rank_table = rank_table.join(label_means.marker.rename("nab_marker_ap"))
    if not np.allclose(rank_table.real_nab, label_means.window, rtol=0, atol=1e-12):
        raise ValueError("E4 NAB AP by model reproduction failed")
    rank_table = rank_table.rename(columns={dataset: f"{dataset}_ap" for dataset in source.dataset.unique()})
    for dataset in (*source.dataset.unique(), "nab_marker"):
        rank_table[f"{dataset}_rank"] = rank_table[f"{dataset}_ap"].rank(ascending=False)
        if dataset != "nab_marker" and not rank_table[f"{dataset}_rank"].eq(old[dataset]).all():
            raise ValueError(f"E4 rank reproduction failed for {dataset}")
    write(rank_table.reset_index(), tables / "rank_model_ap.csv")
    spread = []
    for column in ["synth_eval_ap", "real_nab_ap", "nab_marker_ap", "real_microsoft_ap"]:
        scores = rank_table[column]
        spread.append(dict(dataset=column.removesuffix("_ap"), models=len(scores), minimum=scores.min(),
                           maximum=scores.max(), std=scores.std(ddof=0), range=scores.max() - scores.min(),
                           gap_median=np.median(np.diff(np.sort(scores))),
                           rho_synth=spearmanr(scores, rank_table.synth_eval_ap).statistic))
    write(pd.DataFrame(spread), tables / "rank_dispersion.csv")

    # Sample whole NAB series, with all detectors evaluated on the identical resample.
    nab = source[source.dataset.eq("real_nab")].pivot(index="source", columns="model", values="PR-AUC").dropna()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(nab), size=(1000, len(nab)))
    scores = nab.to_numpy()[idx].mean(axis=1)
    rank_draws = pd.DataFrame(scores, columns=nab.columns).rank(axis=1, ascending=False)
    bootstrap = []
    best_nab = rank_table.real_nab_ap.idxmax()
    best_synth = rank_table.synth_eval_ap.idxmax()
    for model in nab.columns:
        gap = scores[:, nab.columns.get_loc(model)] - scores[:, nab.columns.get_loc(best_nab)]
        values = rank_draws[model].to_numpy()
        bootstrap.append(dict(model=model, series=len(nab), draws=len(idx), reference=best_nab,
                              ap_diff=rank_table.loc[model, "real_nab_ap"] - rank_table.loc[best_nab, "real_nab_ap"],
                              ap_diff_lo=np.quantile(gap, .025), ap_diff_hi=np.quantile(gap, .975),
                              rank_lo=np.quantile(values, .025), rank_hi=np.quantile(values, .975),
                              top_count=int((values == 1).sum())))
    write(pd.DataFrame(bootstrap), tables / "rank_nab_bootstrap.csv")
    y = rank_table.synth_eval_rank
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), sharex=True, sharey=True)
    for ax, key, title in zip(axes, ("real_nab_rank", "nab_marker_rank"), ("NAB 공식 구간", "NAB 대표 시점")):
        x = rank_table[key]
        rho = spearmanr(x, y).statistic
        ax.plot([1, len(x)], [1, len(x)], color="#b1b1b1", ls=":", label="순위 일치")
        ax.scatter(y, x, color=COLORS[0], label="탐지기 19종")
        for model in dict.fromkeys([best_nab, best_synth, "context_lstm"]):
            ax.annotate(model, (y[model], x[model]), xytext=(4, 4), textcoords="offset points", fontsize=8)
        ax.set_title(f"{title} · 스피어만 {rho:.3f}")
        ax.set_xlabel("평가 주입 PR-AUC 순위")
        ax.grid(alpha=.16)
        ax.legend(loc="lower right", fontsize=8)
    axes[0].set_ylabel("NAB PR-AUC 순위")
    save_figure(fig, figs, "rank_nab",
                "대각선 가까이일수록 순위가 같고, 오른쪽은 같은 시험 시계열을 NAB 대표 시점으로 다시 채점한 결과다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables/e5")
    parser.add_argument("--figures", type=Path, default=ROOT / "results/figures/failures")
    args = parser.parse_args()
    tables, figs = args.tables, args.figures
    for folder in (tables, figs):
        folder.mkdir(parents=True, exist_ok=True)
    setup_plots()
    config = read_config(ROOT / "configs/e4.yaml")
    specs, compositions, _ = development_selection(config, ROOT / "results/tables/e0")
    e1_e3 = ROOT / "results/tables/e1_e3"
    thresholds = pd.read_csv(e1_e3 / "thresholds.csv")
    dev_thresholds = pd.read_csv(ROOT / "results/tables/e0/thresholds.csv")
    metrics = pd.read_csv(e1_e3 / "per_series.csv")
    all_specs = specs | {model: "24h" for model in CONTEXT if model not in specs}
    synthetic = Dataset("synth_eval", all_specs, thresholds)
    nab, ms = (Dataset(name, specs, thresholds) for name in ("real_nab", "real_microsoft"))
    amplitude(synthetic, tables, figs)
    rank_ties(synthetic, compositions, tables)
    echo(synthetic, dev_thresholds, tables, figs)
    real_event_coverage((nab, ms), tables, figs)
    event_case_metrics(synthetic, specs, tables, figs)
    level_shift_fpr(nab, tables, figs)
    normal_spikes(nab, tables, figs)
    unclear_cases((nab, ms), tables, figs)
    failed_injections(synthetic, metrics, tables, figs)
    ranking(nab, compositions, tables, figs)
    files = sorted(tables.glob("*.csv"))
    (tables / "sha256.txt").write_text(
        "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in files), encoding="utf-8")
    print(f"E5: {len(files)} tables, {len(list(figs.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
