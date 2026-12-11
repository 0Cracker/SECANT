"""Render the SECANT report figures from the completed experiment artifacts."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import evaluate, fusion_v3, hc_measure, p3_final, stat_compare
from src.data import load_series
from src.run import manifest_entries, window_steps
from src.scoring import fit_thresholds

DATA = ROOT / "data" / "eval"
RESULTS = ROOT / "results"
OUT = ROOT / "reports" / "figures"
DPI = 200
INK = "#172C40"
MUTED = "#4D6274"
GRID = "#DCE5EE"
TEAL = "#087A79"
TEAL_LIGHT = "#E7F5F3"
BLUE = "#245CA1"
BLUE_LIGHT = "#EAF1FC"
AMBER = "#A54A08"
VIOLET = "#794AA1"
VIOLET_LIGHT = "#F0E7F6"
SLATE_LIGHT = "#F2F5F8"
NORMAL_QUANTILE = 0.99  # Same percentile as src.scoring.fit_thresholds.


def read_json(path):
    return json.loads(path.read_text())


def heading(fig, title, detail=None):
    fig.text(.06, .945, title, fontsize=19, fontweight="bold", va="top")
    if detail:
        fig.text(.06, .889, detail, fontsize=10.5, color=MUTED, va="top")


def save(fig, stem):
    for suffix in ("png", "svg"):
        path = OUT / f"{stem}.{suffix}"
        options = {"metadata": {"Date": None}} if suffix == "svg" else {}
        fig.savefig(path, dpi=DPI, **options)
        print(f"  wrote {path.relative_to(ROOT)}")
    plt.close(fig)


def time_panel(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.75)
    ax.grid(axis="x", color=GRID, linewidth=.65)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def shade_events(axes, times, events, interval):
    half_step = pd.Timedelta(minutes=interval / 2)
    for event in events:
        for ax in axes:
            ax.axvspan(times[event.start] - half_step, times[event.stop - 1] + half_step,
                       color=VIOLET_LIGHT, linewidth=0, zorder=0)


def fig_fixed_threshold():
    folder = DATA / p3_final.SYNTH
    # The purchase-rate series shows a strong daily cycle. Event 2 has a positive
    # dawn spike below the daytime cutoff, and the same view has four false-alert days.
    sid = "purchase-04__local_spike__k4__r2"
    entry = manifest_entries(folder)[sid]
    series = load_series(folder / "series" / f"{sid}.csv")
    events = evaluate.read_events(folder)[sid]
    event = next(event for event in events if event.event_id == "2")
    times, values = series.timestamps, series.frame.value.to_numpy()
    start = times[event.start].normalize() - pd.Timedelta(days=1)
    stop = start + pd.Timedelta(days=4)
    show = (times >= start) & (times < stop)
    assert show.any() and (series.splits[show] == "test").all()

    day = (times.hour >= 10) & (times.hour < 19)
    dawn = times.hour < 6
    normal = series.labels == 0
    val = (series.splits == "val") & normal
    high = np.quantile(values[val & day], NORMAL_QUANTILE)
    low = np.quantile(values[val & dawn], NORMAL_QUANTILE)
    false_alerts = show & day & normal & (values >= low)
    false_days = times[false_alerts].normalize().nunique()
    assert low < values[event.start] < high and dawn[event.start]
    assert false_days == times[show].normalize().nunique()

    horizon = read_json(stat_compare.OUT / "dev_window_choice.json")["chosen"]["stl_resid"]
    _, score = stat_compare.detector_score("stl_resid", entry, series, horizon)
    interval = entry["interval_minutes"]
    cutoff = fit_thresholds(pd.DataFrame({"point": score}), series,
                            post_window=window_steps("24h", interval))["point"]
    assert cutoff is not None and score[event.start] >= cutoff

    fig, (raw_ax, stl_ax) = plt.subplots(2, 1, figsize=(11.4, 6.5), sharex=True,
                                         gridspec_kw={"height_ratios": [1.5, 1]})
    fig.subplots_adjust(left=.105, right=.94, top=.735, bottom=.12, hspace=.43)
    heading(fig, "Fixed cutoffs miss the daily context",
            f"Consumer purchase rate  •  {entry['source']}  •  Held-out test excerpt")
    legend = [Patch(facecolor=VIOLET_LIGHT, label="Injected spike"),
              Line2D([], [], color=AMBER, marker="o", linestyle="none", markersize=5,
                     markerfacecolor="white", label="False daytime alert at dawn cutoff")]
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.055, .848),
               frameon=False, ncol=2, columnspacing=1.7)
    visible_events = [event for event in events if show[event.start]]
    shade_events((raw_ax, stl_ax), times, visible_events, interval)
    for ax in (raw_ax, stl_ax):
        time_panel(ax)
        ax.set_xlim(start, stop)

    raw_ax.set_title("Raw value and two fixed cutoffs", loc="left", fontweight="bold", pad=9)
    raw_ax.set_ylabel("Purchase rate (source units)")
    raw_ax.plot(times[show], values[show], color=INK, linewidth=1.65)
    raw_ax.scatter(times[false_alerts], values[false_alerts], facecolor="white", edgecolor=AMBER,
                   s=18, linewidth=.95, zorder=4)
    raw_ax.set_ylim(0, max(high, values[show].max()) * 1.24)
    fixed_lines = [raw_ax.axhline(level, color=color, linestyle="--", linewidth=1.15,
                                  label=f"{name} ({level:.1f})")
                   for level, name, color in ((high, "Daytime cutoff", BLUE), (low, "Dawn cutoff", AMBER))]
    raw_ax.legend(handles=fixed_lines, loc="lower right", bbox_to_anchor=(1.003, 1.005),
                  borderaxespad=0, frameon=False, ncol=2, fontsize=9, labelcolor="linecolor")

    stl_ax.set_title("STL residual score and validation cutoff", loc="left", fontweight="bold", pad=9)
    stl_ax.set_ylabel("STL residual score")
    stl_ax.plot(times[show], score[show], color=TEAL, linewidth=1.6)
    stl_line = stl_ax.axhline(cutoff, color=MUTED, linestyle="--", linewidth=1.15,
                             label=f"Normal validation P99 ({cutoff:.2f})")
    stl_ax.set_ylim(0, max(cutoff, score[show].max()) * 1.23)
    stl_ax.legend(handles=[stl_line], loc="lower right", bbox_to_anchor=(1.003, 1.005),
                  borderaxespad=0, frameon=False, fontsize=9, labelcolor="linecolor")
    for ax, y, label, offset in (
        (raw_ax, values[event.start], "Dawn spike missed", (22, 17)),
        (stl_ax, score[event.start], "Same spike detected", (22, 7)),
    ):
        ax.scatter(times[event.start], y, marker="D", color=VIOLET, s=38, zorder=5)
        ax.annotate(label, (times[event.start], y), xytext=offset, textcoords="offset points",
                    ha="left", va="center", fontsize=10, color=VIOLET, fontweight="bold",
                    bbox={"boxstyle": "round,pad=.18", "fc": "white", "ec": "none"},
                    arrowprops={"arrowstyle": "-", "color": VIOLET, "shrinkB": 5})
    stl_ax.xaxis.set_major_locator(mdates.DayLocator())
    stl_ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    stl_ax.set_xlabel("Time (UTC)", labelpad=6)

    print(f"Figure 1 | {sid} | {start:%Y-%m-%d} to {stop:%Y-%m-%d} UTC (end exclusive)")
    print(f"  Daytime cutoff {high:.3f}, dawn cutoff {low:.3f}, "
          f"{false_days} days with false daytime alerts")
    print(f"  Event {event.event_id} at {times[event.start]}: value {values[event.start]:.3f}; "
          f"STL {horizon} setting, score {score[event.start]:.3f}, cutoff {cutoff:.3f}")
    save(fig, "fig1_fixed_threshold")


def data_split_counts():
    split = read_json(DATA / "source_split.json")
    sources = {pool: {row["source"] for row in split["sources"] if row["pool"] == pool}
               for pool in ("dev", "eval")}
    assert sources["dev"].isdisjoint(sources["eval"])
    total = len(split["sources"])
    assert (total, len(sources["dev"]), len(sources["eval"])) == (20, 11, 9)
    assert total == len(sources["dev"] | sources["eval"])

    counts, split_entries = {}, []
    for pool, dataset, expected in (("dev", p3_final.DEV, (184, 1090)),
                                    ("eval", p3_final.SYNTH, (239, 1157))):
        folder = DATA / dataset
        manifest = read_json(folder / "manifest.json")
        entries = manifest_entries(folder)
        events = pd.read_csv(folder / "events.csv")
        counts[dataset] = len(entries), len(events)
        assert counts[dataset] == expected
        assert set(manifest["sources"]) == {row["source"] for row in entries.values()} == sources[pool]
        assert set(events.series_id) == entries.keys()
        by_subtype = Counter()
        for event in events.itertuples(index=False):
            row = entries[event.series_id]
            assert row["test_start"] <= event.start < event.stop <= row["test_stop"]
            assert event.subtype == row["injection_subtype"]
            strength = row["injection_strength"]
            key = event.subtype if strength is None else f"{event.subtype}:{strength}"
            by_subtype[key] += 1
        assert by_subtype == {key: row["events"] for key, row in manifest["counts"].items()}
        assert len(by_subtype) == 15
        split_entries.extend(entries.values())

    train = round(100 * split["rules"]["train_fraction"])
    test_start = round(100 * sum(row["test_start"] for row in split_entries)
                       / sum(row["test_stop"] for row in split_entries))
    percentages = train, test_start - train, 100 - test_start
    assert percentages == (60, 15, 25)
    for row in split_entries:
        assert row["train_anomaly_points"] == row["val_anomaly_points"] == 0
        assert row["train_start"] == 0
        assert row["train_stop"] == row["val_start"] == row["test_stop"] * train // 100
        assert row["val_stop"] == row["test_start"] == row["test_stop"] * test_start // 100

    real_counts = {}
    p3_summary = pd.read_csv(RESULTS / "p3" / "real_model_pr_auc.csv")
    for dataset, expected in ((p3_final.NAB, (23, 22)), (p3_final.MICROSOFT, (17, 17))):
        folder = DATA / dataset
        entries = manifest_entries(folder)
        events = pd.read_csv(folder / "events.csv")
        test_starts = events.series_id.map({sid: row["splits"]["test"]["start"]
                                           for sid, row in entries.items()})
        assert test_starts.notna().all()
        available = len({row["source"] for row in entries.values()})
        scored = events.loc[events.start.ge(test_starts), "series_id"].nunique()
        assert (available, scored) == expected
        assert set(p3_summary.loc[p3_summary.dataset.eq(dataset), "sources"]) == {scored}
        real_counts[dataset] = scored
    return total, sources, percentages, len(by_subtype), counts, real_counts


def card(ax, x, y, width, height, title, detail=None, *, face=SLATE_LIGHT, color=INK,
         title_size=12, detail_size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0,rounding_size=.014",
                                linewidth=1, edgecolor=GRID, facecolor=face, zorder=2))
    title_y = y + height * (.64 if detail else .5)
    ax.text(x + width / 2, title_y, title, ha="center", va="center", color=color,
            fontsize=title_size, fontweight="bold", zorder=3)
    if detail:
        ax.text(x + width / 2, y + height * .29, detail, ha="center", va="center", color=MUTED,
                fontsize=detail_size, linespacing=1.2, zorder=3)


def arrow(ax, start, end, *, dashed=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                 linewidth=1.25, color=MUTED, shrinkA=0, shrinkB=0,
                                 linestyle="--" if dashed else "-", zorder=1))


def fig_data_split():
    total, pools, ratios, subtypes, counts, real = data_split_counts()
    train, val, test = ratios
    fig = plt.figure(figsize=(11.4, 6.7))
    heading(fig, "How the development and evaluation datasets were built")
    ax = fig.add_axes([.06, .065, .88, .78], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    card(ax, .15, .865, .365, .115, f"{total} source series")
    centers = (.16, .505)
    ax.plot([.3325, .3325], [.865, .829], color=MUTED, linewidth=1.25)
    ax.plot([centers[0], centers[1]], [.829, .829], color=MUTED, linewidth=1.25)
    for x, (pool, dataset, name, note, face, color) in zip(centers, (
        ("dev", p3_final.DEV, "Development", "Model and window selection", TEAL_LIGHT, TEAL),
        ("eval", p3_final.SYNTH, "Evaluation", "Sealed until the final evaluation", BLUE_LIGHT, BLUE),
    )):
        arrow(ax, (x, .829), (x, .78))
        card(ax, x - .159, .652, .318, .128, f"{name}  |  {len(pools[pool])} sources", note,
             face=face, color=color)
        arrow(ax, (x, .652), (x, .583))

        # The three chronological blocks share a lane but only Test feeds injection.
        ax.text(x, .557, "Chronological split within each source", fontsize=9.7, ha="center", color=MUTED)
        for dx, width, ratio, label in ((-.159, .088, train, "Train"), (-.064, .127, val, "Normal val."),
                                        (.07, .089, test, "Test")):
            card(ax, x + dx, .411, width, .105, f"{ratio}%", label, title_size=11,
                 detail_size=8.7, face=face if label == "Test" else SLATE_LIGHT,
                 color=color if label == "Test" else INK)

        test_x = x + .1145
        arrow(ax, (test_x, .411), (test_x, .335))
        card(ax, x - .159, .217, .318, .118, f"Inject {subtypes} anomaly subtypes", "Test segment only",
             title_size=11)
        arrow(ax, (x, .217), (x, .14))
        series_count, event_count = counts[dataset]
        card(ax, x - .159, .014, .318, .126, dataset,
             f"{series_count:,} series  /  {event_count:,} events", face=face, color=color)

    ax.plot([.691, .691], [.055, .80], color=GRID, linewidth=1.1, linestyle="--")
    ax.text(.848, .746, "Real labeled benchmarks", ha="center", va="center",
            fontsize=12, fontweight="bold")
    card(ax, .723, .578, .25, .115, "NAB", f"{real[p3_final.NAB]} sources in P3", face=VIOLET_LIGHT)
    card(ax, .723, .435, .25, .115, "Microsoft", f"{real[p3_final.MICROSOFT]} sources in P3",
         face=VIOLET_LIGHT)
    ax.plot([.973, .995, .995], [.6355, .6355, .302], color=MUTED, linewidth=1.25, linestyle="--")
    ax.plot([.973, .995], [.4925, .4925], color=MUTED, linewidth=1.25, linestyle="--")
    arrow(ax, (.995, .302), (.973, .302), dashed=True)
    card(ax, .723, .243, .25, .118, "Robustness only", "No type labels used", title_size=11)

    print(f"Figure 2 | {total} sources: {len(pools['dev'])} dev / {len(pools['eval'])} eval; "
          f"{train}/{val}/{test} split; {subtypes} injection subtypes")
    print(f"  {counts}; real sources evaluated: {real}")
    save(fig, "fig2_data_split")


def fig_scoring_flow():
    fig = plt.figure(figsize=(11.4, 4.25))
    heading(fig, "From recent observations to an alert")
    ax = fig.add_axes([.06, .09, .88, .70], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    card(ax, .002, .537, .17, .26, "Recent window", "+ calendar features\nwhen available",
         detail_size=8.8)
    card(ax, .201, .537, .199, .26, "Detector", "Prediction, reconstruction,\nor statistical",
         face=BLUE_LIGHT, color=BLUE, detail_size=8.8)
    card(ax, .429, .537, .153, .26, "Raw error", "Per time step")
    card(ax, .611, .537, .15, .26, "Anomaly score", face=TEAL_LIGHT, color=TEAL, title_size=11.1)
    card(ax, .79, .537, .208, .26, "Alert if score ≥ cutoff", face=TEAL_LIGHT, color=TEAL, title_size=11)
    for a, b in ((.172, .201), (.400, .429), (.582, .611), (.761, .790)):
        arrow(ax, (a, .667), (b, .667))

    card(ax, .201, .094, .199, .24, "Untrained control", "Same architecture", title_size=11.5)
    ax.plot([.087, .087, .185], [.537, .214, .214], color=MUTED, linewidth=1.25, linestyle="--")
    arrow(ax, (.185, .214), (.201, .214), dashed=True)
    ax.plot([.400, .5055], [.214, .214], color=MUTED, linewidth=1.25, linestyle="--")
    arrow(ax, (.5055, .214), (.5055, .537), dashed=True)

    card(ax, .79, .094, .208, .24, f"{NORMAL_QUANTILE * 100:.0f}th percentile cutoff",
         "Normal validation scores", title_size=10.4, detail_size=9)
    arrow(ax, (.894, .334), (.894, .537), dashed=True)
    print("Figure 3 | Scoring flow and normal-validation P99 cutoff")
    save(fig, "fig3_scoring_flow")


def fig_heatmap():
    models = {
        "rolling_z": "Rolling Z-score", "stl_resid": "STL residual", "rolling_stats": "Rolling statistics",
        "stat_hybrid_fisher": "Statistical hybrid", "lstm": "LSTM prediction", "lstm_ae": "LSTM autoencoder",
        "mixed__fuse_fisher": "Hybrid (DL + stat)",
    }
    types = ["Point", "Collective", "Contextual"]
    table = pd.read_json(stat_compare.OUT / "pr_auc.json")
    selected = table.loc[table.model.isin(models) & table.type.isin(types)]
    matrix = selected.pivot(index="model", columns="type", values="value")
    matrix = matrix.reindex(index=list(models), columns=types)
    selected_sources = selected.groupby("type").sources.unique()
    source_counts = [int(selected_sources[kind].item()) for kind in types]
    values = matrix.to_numpy()
    assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()

    fig = plt.figure(figsize=(8.8, 6.05))
    heading(fig, "How detector performance varies by anomaly type",
            "Test-set pointwise PR-AUC averaged across sources  •  Higher is better")
    ax = fig.add_axes([.347, .075, .50, .675])
    cmap = mpl.colormaps["cividis"]
    row_edges = np.arange(len(models) + 1) - .5
    column_edges = np.arange(len(types) + 1) - .5
    heat = ax.pcolormesh(column_edges, row_edges, values, cmap=cmap, vmin=0, vmax=1)
    ax.invert_yaxis()
    ax.set_xticks(range(len(types)), [f"{kind}\n({n} sources)" for kind, n in zip(types, source_counts)])
    ax.set_yticks(range(len(models)), list(models.values()))
    ax.tick_params(axis="both", length=0, pad=8, labelsize=11, top=True, bottom=False,
                   labeltop=True, labelbottom=False)
    ax.spines[:].set_visible(False)
    ax.set_xticks(column_edges, minor=True)
    ax.set_yticks(row_edges, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.tick_params(which="minor", length=0)
    for row in (3.5, 5.5):
        ax.axhline(row, color="white", linewidth=4)
        ax.axhline(row, color=INK, linewidth=1.15)
    for (i, j), value in np.ndenumerate(values):
        rgb = cmap(value)[:3]
        channels = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in rgb]
        luminance = np.dot(channels, [.2126, .7152, .0722])
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="black" if luminance > .179 else "white",
                fontsize=12, fontweight="bold" if value == values[:, j].max() else "normal")
    color_ax = fig.add_axes([.877, .075, .018, .675])
    colorbar = fig.colorbar(heat, cax=color_ax, ticks=np.linspace(0, 1, 6))
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=2, colors=MUTED)
    colorbar.set_label("PR-AUC", labelpad=8)

    print(f"Figure 4 | {matrix.shape[0]} detectors × {matrix.shape[1]} types; sources {source_counts}")
    save(fig, "fig4_heatmap_6x3")


def fig_real_demo():
    dataset = p3_final.NAB
    # Keep the same two official windows and seed so the final detector and
    # its references can be compared on identical observations.
    sid = "machine_temperature_system_failure"
    hybrid = p3_final.FISHER
    models = {hybrid: ("Hybrid", VIOLET), "lstm": ("LSTM prediction", BLUE),
              "calendar_median": ("Calendar median", TEAL)}
    score_seed = hc_measure.SEEDS[0]
    # P3 read_data expects the dataset's unversioned directory name and computes
    # fusion as part of its reader. Alias the finalized v3 files in a temporary
    # workspace so the older unversioned files under results are never selected.
    config_models = tuple(dict.fromkeys(("lstm", "calendar_median", *fusion_v3.COMPOSITIONS["mixed"])))
    config = hc_measure.fit_config(dataset, config_models, hc_measure.SEEDS)
    config["untrained"] = False
    score_dir = RESULTS / "scores" / p3_final.DATASETS[dataset]
    with TemporaryDirectory(prefix="secant-report-") as temp:
        workspace = Path(temp)
        (workspace / "scores").mkdir()
        (workspace / "scores" / dataset).symlink_to(score_dir, target_is_directory=True)
        data = p3_final.read_data(dataset, workspace, config)

    entry, series = data.inputs[sid]
    times, values = series.timestamps, series.frame.value.to_numpy()
    events = [event for event in data.events[sid] if event.event_id in ("3", "4")]
    assert len(events) == 2 and all(series.splits[event.start] == "test" for event in events)
    interval = entry["interval_minutes"]
    post_window = window_steps("24h", interval)
    # P3 reconstructs fusion when it reads the components. Plot the persisted
    # final fusion partition instead, using P3's window to locate that partition.
    hybrid_window, _ = data.scores[sid, hybrid, score_seed]
    hybrid_path = evaluate.partition_for(score_dir.name, hybrid, hybrid_window, score_seed, RESULTS)
    hybrid_record = pd.read_parquet(hybrid_path, filters=[("series_id", "==", sid)])
    scores = pd.DataFrame({
        hybrid: evaluate.aligned_raw(hybrid_record, dataset, sid, series),
        "lstm": data.scores[sid, "lstm", score_seed][1],
        "calendar_median": data.scores[sid, "calendar_median", score_seed][1],
    })
    cutoffs = fit_thresholds(scores, series, post_window=post_window)
    assert all(cutoff is not None and cutoff > 0 for cutoff in cutoffs.values())
    alerts = scores.ge(pd.Series(cutoffs))
    hits = {event.event_id: alerts.iloc[event.start:event.stop].sum() for event in events}
    gap = pd.Timedelta(days=1)
    start, stop = times[events[0].start] - gap, times[events[-1].stop - 1] + gap
    show = (times >= start) & (times <= stop)
    assert (series.splits[show] == "test").all()
    assert [(event.start, event.stop) for event in data.events[sid] if show[event.start]] == [
        (event.start, event.stop) for event in events
    ]
    normal = show & (series.labels == 0)
    finite_normal = np.isfinite(scores.loc[normal])
    normal_counts = finite_normal.sum()
    normal_alerts = (alerts.loc[normal] & finite_normal).sum()

    fig, axes = plt.subplots(4, 1, figsize=(11.4, 8.25), sharex=True,
                             gridspec_kw={"height_ratios": [1.3, 1, 1, 1]})
    fig.subplots_adjust(left=.105, right=.94, top=.765, bottom=.09, hspace=.57)
    heading(fig, "Final detector (Hybrid) on a real machine-temperature series",
            f"NAB  •  Held-out test excerpt  •  Seed {score_seed}  •  Score axes use a symmetric log scale")
    fig.legend(handles=[Patch(facecolor=VIOLET_LIGHT, label="Official NAB label window"),
                        Line2D([], [], color=MUTED, linestyle="--", label="Normal validation P99"),
                        Line2D([], [], color=MUTED, marker="o", linewidth=0, markersize=4,
                               label="Score at or above cutoff")],
               loc="upper left", bbox_to_anchor=(.055, .847), frameon=False, ncol=3, columnspacing=1.8)
    for ax in axes:
        time_panel(ax)
        ax.set_xlim(start, stop)
    shade_events(axes, times, events, interval)
    axes[0].plot(times[show], values[show], color=INK, linewidth=1.03)
    axes[0].set_ylabel("Temperature\n(source units)")
    for event in events:
        midpoint = times[event.start] + (times[event.stop - 1] - times[event.start]) / 2
        axes[0].text(midpoint, 1.03, f"NAB window {event.event_id}", color=VIOLET,
                     transform=axes[0].get_xaxis_transform(), ha="center", va="bottom", fontweight="bold")

    for ax, (model, (name, color)) in zip(axes[1:], models.items()):
        cutoff = cutoffs[model]
        ax.set_title(f"{name}  |  Cutoff {cutoff:.3g}", loc="left", fontweight="bold", pad=7)
        ax.set_ylabel("Score")
        raw = scores[model].to_numpy()
        peak = float(np.nanmax(raw[show]))
        alerted = show & alerts[model].to_numpy()
        ax.plot(times[show], raw[show], color=color, linewidth=1.3 if model == hybrid else 1.08)
        ax.scatter(times[alerted], raw[alerted], color=color, s=5, linewidth=0, zorder=3)
        ax.axhline(cutoff, color=MUTED, linestyle="--", linewidth=1.05, zorder=2.5)
        # Keep zero and the cutoff visible while compressing high score spikes.
        ax.set_yscale("symlog", linthresh=cutoff, linscale=.73)
        ax.set_ylim(0, max(peak * 1.13, cutoff * 1.5))
        ax.set_yticks([0, cutoff, peak])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda number, _: f"{number:.3g}"))
        ax.tick_params(axis="y", which="minor", length=0)

    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[-1].set_xlabel("Time (UTC)")
    fig.align_ylabels(axes)

    print(f"Figure 7 | {sid} | {start:%Y-%m-%d %H:%M} to {stop:%Y-%m-%d %H:%M} UTC")
    print(f"  {score_dir.relative_to(ROOT)}; seed {score_seed}; cutoffs "
          + ", ".join(f"{m}={cutoffs[m]:.6g}" for m in models))
    print(f"  Stored Hybrid scores: {hybrid_path.relative_to(ROOT)}")
    for event_id, counts in hits.items():
        print(f"  Alerting points in NAB window {event_id}: "
              + ", ".join(f"{model}={counts[model]}" for model in models))
    print("  Alerting points among normal observations in the excerpt: " + ", ".join(
        f"{model}={normal_alerts[model]}/{normal_counts[model]} "
        f"({normal_alerts[model] / normal_counts[model]:.2%})" for model in models
    ))
    save(fig, "fig7_demo_series")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure7-only", action="store_true", help="Regenerate only the real-series demo.")
    args = parser.parse_args()
    final_run = read_json(RESULTS / "p3" / "final_run_complete.json")
    assert final_run["ok"] and set(p3_final.DATASETS) <= set(final_run["datasets"])
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none",
                         "svg.hashsalt": "secant-report"})
    if not args.figure7_only:
        fig_fixed_threshold()
        fig_data_split()
        fig_scoring_flow()
        fig_heatmap()
    fig_real_demo()


if __name__ == "__main__":
    main()
