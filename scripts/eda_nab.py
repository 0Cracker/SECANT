"""Rebuild the NAB tables and review figures from the pinned data snapshot."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.tsa.seasonal import STL


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "nab"
OUTPUT = ROOT / "eda" / "nab"
PRIMARY = {"realAWSCloudwatch", "realKnownCause"}
TYPES = ["Point", "Collective", "Contextual", "판단불가"]
PERIODS = {"day": 86400, "week": 604800}
# The eight analysis files in legacy/code/configs/default.yaml.
LEGACY_FILES = {
    "realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_53ea38.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv",
    "realAWSCloudwatch/ec2_cpu_utilization_fe7f93.csv",
    "realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv",
    "realAWSCloudwatch/rds_cpu_utilization_e47b3b.csv",
    "realKnownCause/cpu_utilization_asg_misconfiguration.csv",
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def longest_run(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(max(boundaries[1::2] - boundaries[::2], default=0))


def sampling(timestamps, values):
    raw_steps = timestamps.to_series().diff().dt.total_seconds().dropna()
    chronological = pd.Series(values, index=timestamps).groupby(level=0).mean()
    step_seconds = chronological.index.to_series().diff().dt.total_seconds().dropna()
    step = float(step_seconds.mode().iloc[0])
    offsets = (chronological.index - chronological.index[0]).total_seconds().to_numpy()
    on_grid = np.isclose(np.remainder(offsets, step), 0, rtol=0, atol=1e-9)
    expected = int(offsets[-1] // step) + 1
    grid = None
    if on_grid.all():
        grid = np.full(expected, np.nan)
        grid[np.rint(offsets / step).astype(int)] = chronological.to_numpy()
    stats = {
        "modal_step_s": step,
        "min_step_s": raw_steps.min(),
        "max_step_s": raw_steps.max(),
        "irregular_intervals": int(raw_steps.ne(step).sum()),
        "duplicate_timestamp_rows": int(timestamps.duplicated().sum()),
        "backward_intervals": int(raw_steps.lt(0).sum()),
        "missing_grid_slots": expected - len(chronological) if grid is not None else None,
        "off_grid_rows": int((~on_grid).sum()),
        "exact_missing_slots_in_multiple_gaps": int(
            sum(gap / step - 1 for gap in step_seconds if gap > step and gap % step == 0)
        ),
    }
    return step, grid, stats


def periodicity(grid, step):
    result = {}
    if grid is not None:
        series = pd.Series(grid)
        # Fill interior gaps of at most two missing values for STL only.
        groups = series.notna().cumsum()
        short_gap = series.isna() & (series.isna().groupby(groups).transform("sum") <= 2)
        filled = series.mask(short_gap, series.interpolate(limit_area="inside")).to_numpy()
        edges = np.flatnonzero(np.diff(np.r_[False, np.isfinite(filled), False]))
        intervals = zip(edges[::2], edges[1::2])
        start, stop = max(intervals, key=lambda interval: interval[1] - interval[0], default=(0, 0))
        continuous = filled[start:stop]
    for name, seconds in PERIODS.items():
        columns = dict.fromkeys([f"acf_{name}", f"acf_{name}_pairs", f"stl_fs_{name}", f"stl_{name}_rows"])
        if grid is None or seconds % step:
            result.update(columns)
            continue
        lag = int(seconds / step)
        if len(grid) >= 2 * lag:
            left, right = grid[:-lag], grid[lag:]
            mask = np.isfinite(left) & np.isfinite(right)
            pairs = np.count_nonzero(mask)
            columns[f"acf_{name}_pairs"] = pairs
            if pairs >= max(8, len(left) / 2) and np.std(left[mask]) > 0 and np.std(right[mask]) > 0:
                columns[f"acf_{name}"] = np.corrcoef(left[mask], right[mask])[0, 1]
        if len(continuous) >= 3 * lag and np.ptp(continuous) > 0:
            jump = max(1, lag // 10)
            fit = STL(continuous, period=lag, robust=True, seasonal_jump=2,
                      trend_jump=jump, low_pass_jump=jump).fit()
            model_variance = np.var(fit.seasonal + fit.resid)
            if model_variance > 0:
                columns[f"stl_fs_{name}"] = max(0, 1 - np.var(fit.resid) / model_variance)
                columns[f"stl_{name}_rows"] = len(continuous)
        result.update(columns)
    return result


def distribution(values):
    first, q25, median, q75, last = np.quantile(values, [0.01, 0.25, 0.5, 0.75, 0.99])
    iqr = q75 - q25
    block = max(1, len(values) // 20)
    rolling_median = pd.Series(values).rolling(block).median()
    sustained_step = (rolling_median - rolling_median.shift(block)).abs().max()
    decile = max(1, len(values) // 10)
    trend_shift = np.median(values[-decile:]) - np.median(values[:decile])
    return {
        "min_value": np.min(values), "max_value": np.max(values), "median_value": median,
        "q01_value": first, "q99_value": last, "iqr_value": iqr, "sd_value": np.std(values),
        "median_absolute_step": np.median(np.abs(np.diff(values))),
        "zero_fraction": np.mean(values == 0),
        "spearman_time_value": spearmanr(np.arange(len(values)), values).statistic if np.ptp(values) else None,
        "last_first_decile_median_diff": trend_shift,
        "last_first_decile_median_diff_iqr": trend_shift / iqr if iqr else None,
        "max_adjacent_5pct_median_diff": sustained_step,
        "max_adjacent_5pct_median_diff_iqr": sustained_step / iqr if iqr else None,
    }


def label_positions(timestamps, raw_anchors, raw_windows):
    def unique_position(time):
        positions = np.flatnonzero(timestamps == pd.Timestamp(time))
        if len(positions) != 1:
            raise ValueError(f"Expected one observation at label {time}, found {len(positions)}")
        return int(positions[0])

    anchors = sorted(unique_position(time) for time in raw_anchors)
    windows = [(unique_position(a), unique_position(b)) for a, b in raw_windows]
    covered = np.zeros(len(timestamps), dtype=bool)
    for start, end in windows:
        mask = (timestamps >= timestamps[start]) & (timestamps <= timestamps[end])
        rows = np.flatnonzero(mask)
        if not np.array_equal(rows, np.arange(start, end + 1)):
            raise ValueError(f"Window is not contiguous in source row order: {start}, {end}")
        covered |= mask
    return anchors, windows, covered


def split_fields(timestamps, anchors, windows, covered):
    n = len(timestamps)
    p15 = n * 15 // 100
    official = min(p15, 750)
    positive = covered.copy()
    positive[anchors] = True
    first_positive = int(np.flatnonzero(positive)[0]) if positive.any() else n
    later_positive = np.flatnonzero(positive[p15:])
    # Preserve the first known event for test; reserve normal validation samples.
    test_start = min(first_positive, n * 80 // 100)
    val_start = min(n * 60 // 100, test_start * 80 // 100)
    if not (timestamps[:val_start].max() < timestamps[val_start:test_start].min()
            and timestamps[val_start:test_start].max() < timestamps[test_start:].min()):
        raise ValueError("Candidate split overlaps timestamp ranges")
    return {
        "probation_15pct_rows": p15, "nab_probation_rows": official,
        "clean_prefix_rows": first_positive,
        "normal_run_immediately_after_15pct_rows": int(later_positive[0]) if len(later_positive) else n - p15,
        "clean_prefix_remainder_after_15pct_rows": max(0, first_positive - p15),
        "normal_rows_after_15pct": int(np.count_nonzero(~positive[p15:])),
        "longest_normal_run_after_15pct_rows": longest_run(~positive[p15:]),
        "normal_run_immediately_after_nab_probation_rows": max(0, first_positive - official),
        "windows_touching_first_15pct": sum(start < p15 for start, _ in windows),
        "windows_touching_nab_probation": sum(start < official for start, _ in windows),
        "train_rows": val_start, "val_rows": test_start - val_start, "test_rows": n - test_start,
        "val_from_timestamp": timestamps[val_start], "test_from_timestamp": timestamps[test_start],
        "legacy_train_end_idx_exclusive": n * 45 // 100,
        "legacy_test_start_idx": n * 60 // 100,
    }


def scaled(delta, scale):
    if np.isnan(scale):
        return np.full_like(delta, np.nan, dtype=float)
    if scale > 0:
        return delta / scale
    return np.where(delta == 0, 0, np.copysign(np.inf, delta))


def stats(values):
    if not len(values):
        return np.nan, np.nan
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
    iqr_scale = (q75 - q25) / 1.349
    return median, iqr_scale if iqr_scale > 0 else np.std(values)


def max_absolute_z(values, baseline):
    center, scale = stats(baseline)
    if not np.isfinite(center):
        return np.nan
    return float(np.max(np.abs(scaled(values - center, scale))))


def phase_reference(timestamps, values, normal, first, last, mode):
    if not mode:
        return {}, np.full(len(values), np.nan)
    seconds_since_midnight = (timestamps - timestamps.normalize()).total_seconds().to_numpy()
    phase = seconds_since_midnight
    if mode == "week":
        phase = phase + timestamps.day_of_week.to_numpy() * PERIODS["day"]
    target = set(phase[first:last + 1])
    reference = pd.Series(values[normal]).groupby(phase[normal])
    medians = reference.median()
    sizes = reference.size()
    expected = medians.reindex(phase).to_numpy()
    z = []
    for index in range(first, last + 1):
        key = phase[index]
        peers = reference.get_group(key).to_numpy() if key in medians.index else np.array([])
        if len(peers) >= 4:
            center, scale = stats(peers)
            z.append(float(scaled(values[index] - center, scale)))
    return {
        "phase_reference": mode,
        "phase_reference_min_peers": int(sizes.reindex(list(target), fill_value=0).min()),
        "phase_median_abs_z": float(np.median(np.abs(z))) if z else None,
        "phase_fraction_abs_z_ge_3": sum(abs(number) >= 3 for number in z) / (last - first + 1),
    }, expected


def review_evidence(timestamps, values, anchors, windows, normal, start, end, review, train_rows):
    if review is None:
        return {}, np.full(len(values), np.nan)
    first, last = int(review.evidence_start_idx), int(review.evidence_end_idx)
    if not (0 <= first <= last < len(values) and first <= end and last >= start):
        raise ValueError(f"Evidence must overlap window: {review}")
    width = max(12, min(48, last - first + 1))
    # Adjacent flanks can use the current window, but never a different event or label.
    flank_ok = np.ones(len(values), dtype=bool)
    for a, b in windows:
        if (a, b) != (start, end):
            flank_ok[a:b + 1] = False
    flank_ok[anchors] = False
    pre_indices = np.arange(max(0, first - width), first)
    post_indices = np.arange(last + 1, min(len(values), last + 1 + width))
    pre = values[pre_indices[flank_ok[pre_indices]]]
    post = values[post_indices[flank_ok[post_indices]]]
    focus = values[first:last + 1]
    flank = np.r_[pre, post]
    center, scale = stats(flank)
    pre_center, pre_scale = stats(pre)
    q01, q99 = np.quantile(values[normal], [0.01, 0.99])
    train_normal = normal & (np.arange(len(values)) < train_rows)
    phase, expected = phase_reference(timestamps, values, train_normal, first, last, review.phase_reference)
    return {
        "evidence_start_idx": first, "evidence_end_idx": last, "evidence_rows": len(focus),
        "evidence_start_timestamp": timestamps[first], "evidence_end_timestamp": timestamps[last],
        "local_pre_rows": len(pre), "local_post_rows": len(post),
        "local_pre_median": np.median(pre) if len(pre) else None,
        "local_post_median": np.median(post) if len(post) else None,
        "local_baseline_median": center, "local_robust_scale": scale,
        "evidence_min": np.min(focus), "evidence_max": np.max(focus),
        "evidence_median": np.median(focus), "evidence_sd": np.std(focus),
        "local_baseline_sd": np.std(flank) if len(flank) else None,
        "local_pre_sd": np.std(pre) if len(pre) else None,
        "local_post_sd": np.std(post) if len(post) else None,
        "evidence_nonzero_fraction": np.mean(focus != 0),
        "local_baseline_nonzero_fraction": np.mean(flank != 0) if len(flank) else None,
        "evidence_max_abs_local_z": max_absolute_z(focus, flank),
        "evidence_median_abs_local_z": float(np.abs(scaled(np.median(focus) - center, scale))),
        "evidence_median_abs_pre_z": float(np.abs(scaled(np.median(focus) - pre_center, pre_scale))),
        "normal_q01": q01, "normal_q99": q99,
        "evidence_fraction_in_normal_q01_q99": np.mean((focus >= q01) & (focus <= q99)),
        **phase,
    }, expected


def make_figure(figure_path, timestamps, values, windows, anchors, start, end, focus, expected):
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout="constrained")
    n = len(values)
    width = end - start + 1
    left = max(0, start - width)
    right = min(n, end + width + 1)
    for ax, span in zip(axes, [slice(left, right), slice(0, n)]):
        for a, b in windows:
            if a < span.stop and b >= span.start:
                ax.axvspan(timestamps[max(a, span.start)], timestamps[min(b, span.stop - 1)],
                           color="#e99a45", alpha=0.18, label="NAB window" if a == start else None)
        ax.plot(timestamps[span], values[span], color="#193958", lw=0.8, label="Observed")
        if np.isfinite(expected).any() and ax is axes[0]:
            ax.plot(timestamps[span], expected[span], color="#168573", alpha=0.78, lw=1, label="Phase median")
        visible_anchors = [a for a in anchors if span.start <= a < span.stop]
        if visible_anchors:
            ax.scatter(timestamps[visible_anchors], values[visible_anchors], color="#8d2741",
                       s=27, zorder=5, label="NAB point label")
        if focus and ax is axes[0]:
            first, last = focus
            if first == last:
                ax.axvline(timestamps[first], lw=1.2, color="#277c54", label="Reviewed evidence")
            else:
                ax.axvspan(timestamps[first], timestamps[last], color="#277c54", alpha=0.22,
                           label="Reviewed evidence")
        ax.set(xlim=(timestamps[span.start], timestamps[span.stop - 1]), ylabel="Value")
        locator = mdates.AutoDateLocator(minticks=3, maxticks=9)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        ax.grid(alpha=0.15)
    axes[0].legend(loc="best", frameon=False, ncol=3, fontsize=8)
    axes[1].set_title("Full file", loc="left", fontsize=9)
    row_ticks = np.unique(np.linspace(left, right - 1, 5, dtype=int))
    x_top = axes[0].secondary_xaxis("top")
    x_top.set_xticks(mdates.date2num(timestamps[row_ticks]), row_ticks)
    x_top.set_xlabel("Source observation index")
    fig.suptitle(figure_path.stem.replace("__", " / "), fontsize=12, color="#193958")
    fig.savefig(figure_path, dpi=125)
    plt.close(fig)


def test_status(start, end, test_start):
    if start >= test_start:
        return "full"
    if end >= test_start:
        return "clipped"
    return "outside"


def analyze_file(path, key, labels, windows_json, reviews):
    data = pd.read_csv(path)
    timestamps = pd.DatetimeIndex(pd.to_datetime(data["timestamp"], format="mixed"))
    values = data["value"].to_numpy(dtype=float)
    if timestamps.hasnans or not np.isfinite(values).all():
        raise ValueError(f"Missing timestamps or non-finite values: {path}")
    step, grid, samples = sampling(timestamps, values)
    anchors, windows, covered = label_positions(timestamps, labels[key], windows_json[key])
    outside = [a for a in anchors if not covered[a]]
    dataset = path.parent.name
    summary = {
        "file": key, "group": dataset, "rows": len(values), "legacy_subset": key in LEGACY_FILES,
        "start_timestamp": timestamps[0], "end_timestamp": timestamps[-1],
        "span_days": (timestamps[-1] - timestamps[0]).total_seconds() / 86400,
        **samples, "missing_values": int(data["value"].isna().sum()),
        "official_windows": len(windows), "point_labels": len(anchors),
        "window_positive_rows": int(covered.sum()), "window_positive_pct": float(covered.mean() * 100),
        "point_positive_pct": len(anchors) / len(values) * 100,
        "point_labels_outside_windows": len(outside),
        "outside_point_indices": ";".join(map(str, outside)),
        "outside_point_timestamps": ";".join(str(timestamps[a]) for a in outside),
        "window_sizes_rows": ";".join(str(end - start + 1) for start, end in windows),
        **split_fields(timestamps, anchors, windows, covered),
        **periodicity(grid, step), **distribution(values),
    }
    normal = ~covered
    normal[anchors] = False
    events = []
    for number, (start, end) in enumerate(windows, 1):
        event_key = (key, number)
        review = reviews.get(event_key)
        event_anchors = [a for a in anchors if start <= a <= end]
        figure_name = f"{dataset}__{path.stem}__w{number:02d}.png"
        evidence, expected = review_evidence(
            timestamps, values, anchors, windows, normal, start, end, review, summary["train_rows"]
        )
        if dataset in PRIMARY | {"artificialWithAnomaly"}:
            focus = (int(review.evidence_start_idx), int(review.evidence_end_idx)) if review else None
            make_figure(OUTPUT / "figs" / figure_name, timestamps, values, windows, anchors, start, end, focus, expected)
        events.append({
            "file": key, "group": dataset, "window": number, "type": review.type if review else "",
            "window_start_idx": start, "window_end_idx": end, "window_rows": end - start + 1,
            "window_start_timestamp": timestamps[start], "window_end_timestamp": timestamps[end],
            "window_duration_hours": (timestamps[end] - timestamps[start]).total_seconds() / 3600,
            "legacy_subset": summary["legacy_subset"],
            "legacy_test_status": test_status(start, end, summary["legacy_test_start_idx"]),
            "proposed_test_status": test_status(start, end, summary["train_rows"] + summary["val_rows"]),
            "anchor_count": len(event_anchors), "anchor_indices": ";".join(map(str, event_anchors)),
            "anchor_timestamps": ";".join(str(timestamps[a]) for a in event_anchors),
            "anchor_values": ";".join(f"{values[a]:.8g}" for a in event_anchors),
            "anchor_max_abs_global_robust_z": max_absolute_z(values[event_anchors], values[normal]) if event_anchors else None,
            "anchor_relation": "missing" if not event_anchors else "merged" if len(event_anchors) > 1 else "single",
            **evidence,
            "review_note": review.review_note if review else "",
            "figure": f"figs/{figure_name}" if dataset in PRIMARY | {"artificialWithAnomaly"} else "",
        })
    return summary, events


def load_reviews(inspect):
    if inspect:
        return {}
    review_rows = pd.read_csv(OUTPUT / "manual_review.csv", keep_default_na=False)
    if review_rows.duplicated(["file", "window"]).any() or not review_rows["type"].isin(TYPES).all():
        raise ValueError("Invalid or duplicate window reviews")
    if not review_rows["phase_reference"].isin(["", *PERIODS]).all():
        raise ValueError("Unrecognized phase reference")
    return {(row.file, row.window): row for row in review_rows.itertuples(index=False)}


def split_type_counts(events):
    primary = events[events["group"].isin(PRIMARY)]
    rows = []
    for subset, files in [("legacy_files", primary[primary["legacy_subset"]]), ("primary_files", primary)]:
        for split in ("legacy", "proposed"):
            for status in ("full", "clipped", "outside"):
                counts = files.loc[files[f"{split}_test_status"].eq(status), "type"].value_counts()
                row = {"subset": subset, "split": split, "test_status": status}
                row.update({kind: int(counts.get(kind, 0)) for kind in TYPES})
                row["total"] = sum(row[kind] for kind in TYPES)
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Generate review plots before manual classification.")
    args = parser.parse_args()
    (OUTPUT / "figs").mkdir(parents=True, exist_ok=True)
    labels = load_json(DATA / "labels" / "combined_labels.json")
    windows = load_json(DATA / "labels" / "combined_windows.json")
    reviews = load_reviews(args.inspect)
    files = {path.relative_to(DATA / "data").as_posix(): path for path in sorted((DATA / "data").glob("*/*.csv"))}
    if files.keys() != labels.keys() or files.keys() != windows.keys():
        raise ValueError("Official data and label file sets differ")
    if not LEGACY_FILES <= files.keys():
        raise ValueError("Legacy split files missing from the data snapshot")
    expected_reviews = {(key, i) for key in files if files[key].parent.name in PRIMARY for i in range(1, len(windows[key]) + 1)}
    if not args.inspect and reviews.keys() != expected_reviews:
        raise ValueError(f"Missing or extra manual reviews: {reviews.keys() ^ expected_reviews}")
    summaries, events = [], []
    for key, path in files.items():
        summary, file_events = analyze_file(path, key, labels, windows, reviews)
        summaries.append(summary)
        events.extend(file_events)
    file_table = pd.DataFrame(summaries)
    event_table = pd.DataFrame(events)
    file_table.to_csv(OUTPUT / "files.csv", index=False, float_format="%.9g")
    event_table.to_csv(OUTPUT / "windows.csv", index=False, float_format="%.9g")
    if not args.inspect:
        counts = pd.crosstab(event_table["file"], event_table["type"])
        counts = counts.reindex(index=file_table.loc[file_table["group"].isin(PRIMARY), "file"], columns=TYPES, fill_value=0)
        counts["total"] = counts.sum(axis=1)
        counts.to_csv(OUTPUT / "type_counts.csv")
        split_type_counts(event_table).to_csv(OUTPUT / "split_type_counts.csv", index=False)
    print(f"{len(file_table)} files, {len(event_table)} windows, {len(reviews)} manual reviews")


if __name__ == "__main__":
    main()
