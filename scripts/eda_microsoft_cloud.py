"""Gap-aware, retrospective EDA for binary-labelled cloud KPI series."""

from argparse import ArgumentParser
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL


ROOT = Path(__file__).resolve().parents[1]
DATASET = "microsoft_cloud"
HOUR = 3600
DAY = 24 * HOUR
WEEK = 7 * DAY
SEED = 20261209
TYPES = ["Point", "Collective", "Contextual", "Unclear"]
SPLITS = ["train", "validation", "test"]


@dataclass
class Series:
    name: str
    domain: str
    time: np.ndarray
    values: np.ndarray
    labels: np.ndarray
    step: int
    duplicate_rows: int
    null_value_rows: int


def read_microsoft() -> Iterable[tuple[str, str, pd.DataFrame]]:
    with ZipFile(ROOT / "data" / DATASET / "microsoft_cloud.zip") as archive:
        for member in sorted(archive.namelist()):
            path = PurePosixPath(member)
            if len(path.parts) == 4 and path.parts[1] == "data" and path.suffix == ".csv":
                with archive.open(member) as raw:
                    frame = pd.read_csv(raw).rename(columns=str.lower)
                frame["timestamp"] = (
                    pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
                    .dt.as_unit("s")
                    .astype("int64")
                )
                yield path.stem, path.parent.name, frame


def prepare(name: str, domain: str, rows: pd.DataFrame) -> Series:
    rows = rows[["timestamp", "value", "label"]].copy()
    if rows["timestamp"].isna().any() or (rows["timestamp"] == np.iinfo(np.int64).min).any():
        raise ValueError(f"{name}: invalid timestamp")
    if not rows["label"].isin([0, 1]).all():
        raise ValueError(f"{name}: invalid binary label")
    rows["value"] = rows["value"].where(np.isfinite(rows["value"]))
    nulls = int(rows["value"].isna().sum())
    duplicates = int(rows["timestamp"].duplicated().sum())
    if duplicates:
        rows = rows.groupby("timestamp", as_index=False).agg(value=("value", "median"), label=("label", "max"))
    rows = rows.sort_values("timestamp")
    time = rows["timestamp"].to_numpy(dtype=np.int64)
    delta = np.diff(time)
    steps, counts = np.unique(delta, return_counts=True)
    if len(steps) == 0 or np.any(steps <= 0):
        raise ValueError(f"{name}: unable to infer positive cadence")
    return Series(
        name, domain, time, rows["value"].to_numpy(dtype=float),
        rows["label"].to_numpy(dtype=np.int8), int(steps[counts.argmax()]), duplicates, nulls,
    )


def runs(mask: np.ndarray, time: np.ndarray, step: int) -> list[tuple[int, int]]:
    selected = np.flatnonzero(mask)
    if not selected.size:
        return []
    breaks = np.flatnonzero((np.diff(selected) != 1) | (np.diff(time[selected]) != step)) + 1
    starts = np.r_[0, breaks]
    stops = np.r_[breaks - 1, len(selected) - 1]
    return list(zip(selected[starts], selected[stops] + 1))


def robust_scale(values: np.ndarray) -> float:
    center = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - center))
    floor = max(np.finfo(float).tiny, np.max(np.abs(values)) * 1e-12)
    if mad > floor:
        return float(mad)
    lo, hi = np.quantile(values, [0.1, 0.9])
    return float(max((hi - lo) / 2.563, floor))


def normal_acf(series: Series, normal: np.ndarray, seconds: int) -> tuple[float, int]:
    # Correlation of finite normal observations exactly one calendar lag apart.
    t = series.time[normal]
    x = series.values[normal]
    if series.time[-1] - series.time[0] + series.step < 2 * seconds:
        return np.nan, 0
    target = t + seconds
    left = np.flatnonzero(target <= t[-1]) if t.size else np.array([], dtype=int)
    right = np.searchsorted(t, target[left])
    exact = t[right] == target[left]
    a, b = x[left[exact]], x[right[exact]]
    if len(a) < 12 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan, len(a)
    return float(np.corrcoef(a, b)[0, 1]), len(a)


def hourly_features(series: Series, normal: np.ndarray) -> dict:
    hours = series.time // HOUR
    grid = np.arange(hours[0], hours[-1] + 1)
    h = pd.Series(series.values[normal]).groupby(hours[normal]).median().reindex(grid)
    present = h.notna().to_numpy()
    coverage = present.mean()
    longest_gap = max((stop - start for start, stop in runs(~present, grid, 1)), default=0)
    features = {"hourly_normal_coverage": coverage}
    filled = h.interpolate(limit_direction="both").to_numpy()
    for name, period in [("daily", 24), ("weekly", 168)]:
        strength = np.nan
        if coverage >= 0.75 and len(h) >= 3 * period and longest_gap <= period and np.ptp(filled) > 0:
            jump = max(1, period // 10)
            fit = STL(filled, period=period, robust=True, seasonal_jump=jump, trend_jump=jump,
                      low_pass_jump=jump).fit()
            denominator = np.var((fit.seasonal + fit.resid)[present])
            if denominator > 0:
                strength = float(np.clip(1 - np.var(fit.resid[present]) / denominator, 0, 1))
        features[f"stl_{name}_strength"] = strength

    slope, r2 = np.nan, np.nan
    if present.sum() >= 12 and np.ptp(filled[present]) > 0:
        x = grid[present] / (WEEK / HOUR)
        y = h.to_numpy()[present]
        slope = np.polyfit(x - x.mean(), y, 1)[0]
        r2 = np.corrcoef(x, y)[0, 1] ** 2
    features["trend_units_per_week"] = slope
    features["trend_r2"] = r2
    normal_sd = np.std(series.values[normal]) if normal.any() else np.nan
    features["trend_sd_per_week"] = slope / normal_sd if normal_sd > 0 else np.nan
    return features


def phase_baseline(series: Series, normal: np.ndarray, correlations: dict[int, float]):
    """Return normal median and robust scale in the same clock phase across cycles."""
    empty = np.full(series.values.size, np.nan)
    best = (None, empty, empty, np.nan)
    if normal.sum() < 30:
        return best
    values = series.values[normal]
    normal_scale = robust_scale(values)
    ref_loss = np.mean(np.minimum(np.abs(values - np.median(values)), 8 * normal_scale))
    if ref_loss == 0:
        return best
    for period in (DAY, WEEK):
        if not correlations[period] >= 0.20:
            continue
        phase = (series.time % period) // max(series.step, 15 * 60)
        reference = pd.DataFrame({"phase": phase[normal], "cycle": series.time[normal] // period, "value": values})
        # Each cycle contributes one vote to its phase, even when its bin has extra observations.
        seasonal = reference.groupby(["phase", "cycle"])["value"].median().groupby(level="phase")
        median = seasonal.median().where(seasonal.size() >= 5)
        sigma = seasonal.agg(lambda group: robust_scale(group.to_numpy())).where(median.notna())
        center = median.reindex(phase).to_numpy()
        scale = np.maximum(sigma.reindex(phase).to_numpy(), 0.10 * normal_scale)
        valid = np.isfinite(center[normal])
        if valid.mean() < 0.75:
            continue
        loss = np.abs(values - center[normal])
        loss[~valid] = np.abs(values[~valid] - np.median(values))
        improvement = 1 - np.mean(np.minimum(loss, 8 * normal_scale)) / ref_loss
        if improvement >= 0.15 and (best[0] is None or improvement > best[3] + 0.05):
            best = (period, center, scale, improvement)
    return best


def local_evidence(series: Series, normal: np.ndarray, start: int, stop: int, global_scale: float) -> dict:
    x = series.values[start:stop]
    t = series.time
    radius = max(12 * series.step, min(4 * len(x) * series.step, DAY))
    left = t.searchsorted(t[start] - radius)
    right = t.searchsorted(t[stop - 1] + radius, side="right")
    flank = normal[left:right]
    local = series.values[left:right][flank]
    paired_normal = flank[:-1] & flank[1:] & (np.diff(t[left:right]) == series.step)
    normal_change = np.abs(np.diff(series.values[left:right])[paired_normal])
    local_center, local_scale = np.nan, np.nan
    level_fraction, shape_ratio = 0.0, np.nan
    typical_fraction, jump_start, jump_end, change_p99 = (np.nan,) * 4
    if local.size >= 8 and normal[left:start].any() and normal[stop:right].any() and np.isfinite(x).all():
        local_center = float(np.median(local))
        local_scale = max(robust_scale(local), 0.05 * global_scale)
        local_z = (x - local_center) / local_scale
        level_fraction = max(np.mean(local_z >= 3), np.mean(local_z <= -3))
        typical_fraction = np.mean(np.abs(local_z) < 3)
        if normal_change.size >= 6:
            change_p99 = np.quantile(normal_change, 0.99)
            if len(x) >= 4:
                typical_change = max(np.median(normal_change), 0.05 * local_scale)
                shape_ratio = np.median(np.abs(np.diff(x))) / typical_change
        if start > 0 and normal[start - 1] and t[start] - t[start - 1] == series.step:
            jump_start = abs(x[0] - series.values[start - 1])
        if stop < len(t) and normal[stop] and t[stop] - t[stop - 1] == series.step:
            jump_end = abs(series.values[stop] - x[-1])

    status = "pass"
    if not np.isfinite([typical_fraction, jump_start, jump_end, change_p99]).all():
        status = "insufficient_local_evidence"
    elif typical_fraction < 2 / 3:
        status = "local_level_detectable"
    elif max(jump_start, jump_end) > change_p99:
        status = "boundary_jump_detectable"
    return {
        "local_center": local_center, "local_scale": local_scale, "local_level_fraction": level_fraction,
        "local_shape_ratio": shape_ratio, "local_typical_fraction": typical_fraction,
        "start_jump": jump_start, "end_jump": jump_end, "local_normal_diff_p99": change_p99,
        "local_normal_diff_count": normal_change.size, "contextual_local_status": status,
    }


def classify(series: Series, normal: np.ndarray, phase: tuple, start: int, stop: int, global_ref: tuple) -> dict:
    length = stop - start
    x = series.values[start:stop]
    lo, hi, global_center, global_scale = global_ref
    period, center, scale, _ = phase
    g_z = np.abs(x - global_center) / global_scale
    outside = (x < lo) | (x > hi)
    in_range = (x >= lo) & (x <= hi)
    phase_z = (x - center[start:stop]) / scale[start:stop]
    phase_fraction = float(np.mean(in_range & (np.abs(phase_z) >= 3)))
    phase_evidence = max(np.mean(in_range & (phase_z >= 3)), np.mean(in_range & (phase_z <= -3)))
    local = local_evidence(series, normal, start, stop, global_scale)
    phase_candidate = period is not None and in_range.all() and phase_evidence >= 2 / 3

    kind, rule = "Unclear", "criteria_not_met"
    if not np.isfinite(x).all() or not np.isfinite(global_scale):
        rule = "insufficient_normal_or_event_values"
    elif length <= 2 and np.any(outside & (g_z >= 4)):
        kind, rule = "Point", "global_extreme"
    elif phase_candidate and local["contextual_local_status"] == "pass":
        kind, rule = "Contextual", "same_phase_deviation_locally_typical"
    elif length >= 3 and local["local_level_fraction"] >= 2 / 3:
        kind, rule = "Collective", "sustained_local_level"
    elif length >= 4 and local["local_shape_ratio"] >= 3:
        kind, rule = "Collective", "sustained_change_in_roughness"
    return {
        "type": kind, "type_before_local_gate": "Contextual" if phase_candidate else kind,
        "rule": rule, "global_low": lo, "global_high": hi,
        "global_max_abs_z": np.max(g_z), "phase_outlier_fraction": phase_fraction,
        "phase_same_direction_fraction": phase_evidence, "phase_evaluable_fraction": np.isfinite(phase_z).mean(),
        **local,
    }


def series_eda(series: Series) -> tuple[dict, list[dict], tuple]:
    t, x, y, step = series.time, series.values, series.labels, series.step
    normal = (y == 0) & np.isfinite(x)
    delta = np.diff(t)
    # Only the exact multiples identify a number of missing grid slots.
    missing = int(np.sum(delta[delta % step == 0] // step - 1))
    nominal = delta == step
    duration = t[-1] - t[0] + step
    elapsed = t - t[0]
    split = np.searchsorted([0.6 * duration, 0.8 * duration], elapsed, side="right")
    normal_train = normal & (split == 0)
    clean_lengths = np.array([end - start for start, end in runs(normal_train, t, step)], dtype=int)
    longest_clean = clean_lengths.max(initial=0)
    normal_changes = np.abs(np.diff(x)[normal[:-1] & normal[1:] & nominal])

    result = {
        "series": series.name, "domain": series.domain, "points": len(x), "step_seconds": step,
        "span_days": duration / DAY, "null_value_rows": series.null_value_rows,
        "duplicate_rows": series.duplicate_rows, "missing_slots": missing,
        "off_grid_deltas": int(np.sum(delta % step != 0)), "gap_deltas": int(np.sum(delta > step)),
        "anomaly_points": int(y.sum()), "anomaly_rate": y.mean(),
        "train_clean_max_days": longest_clean * step / DAY,
        "train_clean_windows_1h": int(np.sum(clean_lengths // max(1, HOUR // step))),
        "train_clean_windows_24h": int(np.sum(clean_lengths // max(1, DAY // step))),
        "normal_median_abs_change": np.median(normal_changes) if normal_changes.size else np.nan,
        "normal_relative_roughness": np.median(normal_changes) / robust_scale(x[normal]) if normal_changes.size else np.nan,
    }
    correlations = {}
    for name, offset in [("daily", DAY), ("weekly", WEEK)]:
        acf, pairs = normal_acf(series, normal, offset)
        result[f"acf_{name}"] = acf
        result[f"acf_{name}_pairs"] = pairs
        correlations[offset] = acf
    result.update(hourly_features(series, normal))
    phase = phase_baseline(series, normal, correlations)
    result["phase_period_seconds"] = phase[0]
    result["phase_improvement"] = phase[3]

    for index, label in enumerate(SPLITS):
        mask = split == index
        result[f"{label}_points"] = int(mask.sum())
        result[f"{label}_normal_finite_points"] = int((mask & normal).sum())
        result[f"{label}_anomaly_points"] = int(y[mask].sum())
        result[f"{label}_anomaly_rate"] = y[mask].mean() if mask.any() else np.nan

    global_ref = (np.nan,) * 4
    if normal.sum() >= 30:
        norm = x[normal]
        lo, hi = np.quantile(norm, [0.01, 0.99])
        global_ref = (lo, hi, np.median(norm), robust_scale(norm))

    events = []
    for event_id, (start, stop) in enumerate(runs(y == 1, t, step), 1):
        event = classify(series, normal, phase, start, stop, global_ref)
        events.append({
            "event": f"{series.name}:{event_id}", "series": series.name, "domain": series.domain,
            "start_utc": pd.Timestamp(t[start], unit="s", tz="UTC").isoformat(),
            "end_utc": pd.Timestamp(t[stop - 1], unit="s", tz="UTC").isoformat(),
            "start_row": start, "stop_row_exclusive": stop, "length_points": stop - start,
            "duration_minutes": (stop - start) * step / 60,
            "adjacent_gap": (start > 0 and t[start] - t[start - 1] != step)
            or (stop < len(t) and t[stop] - t[stop - 1] != step),
            "series_edge": start == 0 or stop == len(t),
            "zero_points": int(np.sum(x[start:stop] == 0)),
            "split": SPLITS[split[start]] if split[start] == split[stop - 1] else "boundary",
            **event,
        })
    result["events"] = len(events)
    return result, events, phase


def write_plots(sample: pd.DataFrame, plots: dict, output: Path, prefix: str = "review") -> None:
    contextual_audit = prefix == "contextual_review"
    for page, offset in enumerate(range(0, len(sample), 5), 1):
        batch = sample.iloc[offset:offset + 5]
        fig, axes = plt.subplots(len(batch), 1, figsize=(11, 2.45 * len(batch)), squeeze=False, layout="constrained")
        for ax, event in zip(axes[:, 0], batch.itertuples(index=False)):
            series, phase = plots[event.series]
            start, stop = event.start_row, event.stop_row_exclusive
            t = series.time
            padding = max(10 * series.step, min(3 * (stop - start) * series.step, DAY))
            if event.type == "Contextual" and not contextual_audit:
                padding = max(padding, 6 * HOUR)
            left = t.searchsorted(t[start] - padding)
            right = t.searchsorted(t[stop - 1] + padding, side="right")
            region = slice(left, right)
            hr = (t[region] - t[start]) / HOUR
            values = series.values[region].copy()
            gaps = np.flatnonzero(np.diff(t[region]) != series.step) + 1
            line_t = np.insert(hr, gaps, hr[gaps])
            line_x = np.insert(values, gaps, np.nan)
            ax.plot(line_t, line_x, color="#274663", linewidth=1.0, marker=".", markersize=2)
            mid, sigma = phase[1][region], phase[2][region]
            if np.isfinite(mid).any():
                ax.plot(hr, mid, color="#137d66", linewidth=0.95)
                ax.fill_between(hr, mid - 3 * sigma, mid + 3 * sigma, color="#137d66", alpha=0.13)
            ymin, ymax = ax.get_ylim()
            for bound in (event.global_low, event.global_high):
                if ymin <= bound <= ymax:
                    ax.axhline(bound, color="#707070", linestyle=":", linewidth=0.9)
            if (event.type == "Collective" or contextual_audit) and ymin <= event.local_center <= ymax:
                ax.axhline(event.local_center, color="#7951aa", linestyle="--", linewidth=0.9)
            if contextual_audit:
                local_min = max(ymin, event.local_center - 3 * event.local_scale)
                local_max = min(ymax, event.local_center + 3 * event.local_scale)
                if local_min < local_max:
                    ax.axhspan(local_min, local_max, color="#7951aa", alpha=0.08)
            for a, b in runs(series.labels[region] == 1, t[region], series.step):
                ax.axvspan(hr[a] - series.step / (2 * HOUR), hr[b - 1] + series.step / (2 * HOUR),
                           color="#d36517", alpha=0.12)
            ax.scatter((t[start:stop] - t[start]) / HOUR, series.values[start:stop], s=9, color="#a63227", zorder=4)
            ax.set_title(f"{event.review_id:02d}  {event.event}  |  {event.type}  |  n={event.length_points}", fontsize=10, loc="left")
            if contextual_audit:
                ax.set_title(f"Local in range {event.local_typical_fraction:.0%}   "
                             f"Jumps {event.start_jump:.3g} / {event.end_jump:.3g} (P99 {event.local_normal_diff_p99:.3g})",
                             fontsize=9, loc="right")
            ax.set_xlabel("Hours from event start", fontsize=9)
            ax.grid(axis="y", alpha=0.2)
        fig.suptitle("Blue: observed   Red: sampled label   Orange: all labels   Green: same-phase median ±3 scales\n"
                     "Gray dotted: global P1/P99   Purple: local normal median and audit band (±3 scales)", fontsize=11)
        fig.savefig(output / f"{prefix}_{page:02d}.png", dpi=125)
        plt.close(fig)


def write_summary(metrics: pd.DataFrame, events: pd.DataFrame, output: Path) -> None:
    def distribution(values: pd.Series, precision: int = 2) -> str:
        values = values.dropna()
        if values.empty:
            return "—"
        return " / ".join(f"{value:,.{precision}f}" for value in values.quantile([0, 0.25, 0.5, 0.75, 0.9, 1]))

    rows = [
        "# 자동 생성 EDA 표", "", "| 항목 | 값 |", "|---|---:|",
        f"| 시계열 / 파일 분류 | {len(metrics)} / {metrics.domain.nunique()} |",
        f"| 무이상 시계열 | {(metrics.events == 0).sum()} |",
        f"| 관측 시점 / 이상 시점 / 이상률 | {metrics.points.sum():,} / {metrics.anomaly_points.sum():,} / {metrics.anomaly_points.sum() / metrics.points.sum():.3%} |",
        f"| 간격 초: 시계열 수 | {', '.join(f'{k}: {n}' for k, n in metrics.step_seconds.value_counts().sort_index().items())} |",
        f"| 원본 비유한 값 / 중복 / 격자 결측 / 간격 비정수배 | {metrics.null_value_rows.sum():,} / {metrics.duplicate_rows.sum():,} / {metrics.missing_slots.sum():,} / {metrics.off_grid_deltas.sum():,} |",
        f"| 격자 결측률 | {metrics.missing_slots.sum() / (metrics.points.sum() + metrics.missing_slots.sum()):.3%} |",
        f"| 길이, 관측 수 (최소 / Q1 / 중앙 / Q3 / P90 / 최대) | {distribution(metrics.points, 0)} |",
        f"| 시간축 길이, 일 (같은 순서) | {distribution(metrics.span_days)} |",
        f"| 총 사건 수 / 시계열별 사건 수 분포 | {len(events):,} / {distribution(metrics.events, 0)} |",
        f"| 사건 지속시간, 분 (같은 순서) | {distribution(events.duration_minutes)} |",
        f"| 사건 길이, 시점 (같은 순서) | {distribution(events.length_points)} |",
        f"| 분할 경계에 걸친 사건 | {(events.split == 'boundary').sum()} |",
        f"| 격자 결측에 맞닿은 사건 / 계열 경계 사건 | {events.adjacent_gap.sum()} / {events.series_edge.sum()} |",
        f"| train 최장 연속 정상, 일 (같은 순서) | {distribution(metrics.train_clean_max_days)} |",
        f"| train 연속 정상 ≥1 / ≥7 / ≥14일인 시계열 | {' / '.join(str((metrics.train_clean_max_days >= threshold).sum()) for threshold in (1, 7, 14))} |",
        f"| train에서 겹치지 않는 연속 정상 1시간 / 24시간 창 | {metrics.train_clean_windows_1h.sum():,} / {metrics.train_clean_windows_24h.sum():,} |",
        f"| train 오염 0개 시계열 / validation 이상 있는 시계열 / test 이상 있는 시계열 | {(metrics.train_anomaly_points == 0).sum()} / {(metrics.validation_anomaly_points > 0).sum()} / {(metrics.test_anomaly_points > 0).sum()} |",
        f"| 하루 / 한 주 맥락 기준을 채택한 시계열 | {(metrics.phase_period_seconds == DAY).sum()} / {(metrics.phase_period_seconds == WEEK).sum()} |",
        "", "| 정상 시점 특성 | 계산 가능 시계열 | 최솟값 / Q1 / 중앙 / Q3 / P90 / 최댓값 |", "|---|---:|---:|",
    ]
    for column in ["acf_daily", "acf_weekly", "stl_daily_strength", "stl_weekly_strength",
                   "trend_sd_per_week", "trend_r2", "normal_relative_roughness"]:
        rows.append(f"| `{column}` | {metrics[column].count()} | {distribution(metrics[column], 3)} |")

    rows.extend(["", "| 분할 | 관측 | 유한 정상 | 이상 | 이상률 | 시계열별 이상률 분포 |", "|---|---:|---:|---:|---:|---:|"])
    for split in SPLITS:
        n = metrics[f"{split}_points"].sum()
        a = metrics[f"{split}_anomaly_points"].sum()
        normal = metrics[f"{split}_normal_finite_points"].sum()
        rates = distribution(metrics[f"{split}_anomaly_rate"] * 100, 3)
        rows.append(f"| {split} | {n:,} | {normal:,} | {a:,} | {a / n:.3%} | {rates}% |")

    rows.extend(["", "| 유형 | 전체 사건 | 전체 시계열 | train | validation | test | test 시계열 | 분할 경계 | 전체 결측 인접 | test 결측·계열 경계 없음 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for kind in TYPES:
        group = events[events.type == kind]
        counts = " | ".join(str((group.split == split).sum()) for split in SPLITS)
        clean_test = ((group.split == "test") & ~group.adjacent_gap & ~group.series_edge).sum()
        rows.append(f"| {kind} | {len(group):,} | {group.series.nunique()} | {counts} | "
                    f"{group[group.split == 'test'].series.nunique()} | {(group.split == 'boundary').sum()} | "
                    f"{group.adjacent_gap.sum()} | {clean_test} |")

    rows.extend(["", "| 유형 | 전체 전 → 후 | test 전 → 후 | 결측·계열 경계 없는 test 전 → 후 |",
                 "|---|---:|---:|---:|"])
    test = events.split == "test"
    clean_test = test & ~events.adjacent_gap & ~events.series_edge
    for kind in TYPES:
        before = events.type_before_local_gate == kind
        after = events.type == kind
        rows.append(f"| {kind} | {before.sum()} → {after.sum()} | {(before & test).sum()} → {(after & test).sum()} | "
                    f"{(before & clean_test).sum()} → {(after & clean_test).sum()} |")
    contextual = events[events.type_before_local_gate == "Contextual"]
    if not contextual.empty:
        rows.extend(["", "| 이전 Contextual의 국소 검사 | 최종 유형 | 전체 | test | 결측·계열 경계 없는 test |",
                     "|---|---|---:|---:|---:|"])
        for (status, kind), group in contextual.groupby(["contextual_local_status", "type"]):
            rows.append(f"| {status} | {kind} | {len(group)} | {test.loc[group.index].sum()} | "
                        f"{clean_test.loc[group.index].sum()} |")
        rows.extend(["", "| KPI | Contextual 전체 전 → 후 | test 전 → 후 | 결측·계열 경계 없는 test 전 → 후 |",
                     "|---|---:|---:|---:|"])
        for kpi, group in contextual.groupby("series"):
            after = group.type == "Contextual"
            kpi_test, kpi_clean_test = test.loc[group.index], clean_test.loc[group.index]
            rows.append(f"| `{kpi}` | {len(group)} → {after.sum()} | {kpi_test.sum()} → {(after & kpi_test).sum()} | "
                        f"{kpi_clean_test.sum()} → {(after & kpi_clean_test).sum()} |")

    points = events[events.type == "Point"]
    if len(points):
        largest = points.series.value_counts().idxmax()
        largest_points = points[points.series == largest]
        all_zero = (points.zero_points == points.length_points).sum()
        rows.extend(["", f"Point 최다 시계열 `{largest}`에 {len(largest_points):,}/{len(points):,}건, "
                         f"그중 결측 인접 {largest_points.adjacent_gap.sum():,}건. "
                         f"Point 구간의 관측값이 모두 0인 사건은 {all_zero:,}건."])

    rows.extend(["", "| 길이(시점) | 1 | 2 | 3–5 | 6–24 | 25–144 | 145+ |", "|---|---:|---:|---:|---:|---:|---:|"])
    bins = pd.cut(events.length_points, bins=[0, 1, 2, 5, 24, 144, np.inf])
    rows.append("| 사건 수 | " + " | ".join(f"{count:,}" for count in bins.value_counts(sort=False)) + " |")
    rows.extend(["", "| 파일 분류 | 시계열 | 사건 | Point | Collective | Contextual | Unclear |", "|---|---:|---:|---:|---:|---:|---:|"])
    for domain, series in metrics.groupby("domain"):
        group = events[events.domain == domain]
        counts = " | ".join(str((group.type == kind).sum()) for kind in TYPES)
        rows.append(f"| {domain} | {len(series)} | {len(group)} | {counts} |")
    rows.extend(["", "| 육안 검수 | 유형 지지 | 보류 | 유형 불일치 |", "|---|---:|---:|---:|"])
    for label, filename in [("전체 무작위 표본", "visual_review.csv"), ("남은 Contextual", "contextual_visual_review.csv")]:
        audit_path = output / filename
        if audit_path.is_file():
            audit = pd.read_csv(audit_path)
            counts = audit["assessment"].value_counts()
            rows.append(f"| {label} {len(audit)}건 | {counts.get('supported', 0)} | {counts.get('uncertain', 0)} | "
                        f"{counts.get('disagree', 0)} |")
    (output / "summary.md").write_text("\n".join(rows) + "\n", encoding="utf-8")


def analyze(dataset: str, rows: Iterable[tuple[str, str, pd.DataFrame]]) -> None:
    output = ROOT / "eda" / dataset
    output.mkdir(parents=True, exist_ok=True)
    series_results, events, plots = [], [], {}
    for name, domain, frame in rows:
        series = prepare(name, domain, frame)
        metrics, cases, phase = series_eda(series)
        series_results.append(metrics)
        events.extend(cases)
        plots[name] = (series, phase)
    metrics = pd.DataFrame(series_results)
    events = pd.DataFrame(events)
    if not len(events) or events.event.duplicated().any():
        raise ValueError("Expected unique labelled events")
    pd.testing.assert_series_equal(
        events.groupby("series").length_points.sum().reindex(metrics.series, fill_value=0),
        metrics.set_index("series").anomaly_points, check_names=False,
    )
    sample = events.sample(n=min(20, len(events)), random_state=SEED).reset_index(drop=True)
    sample.insert(0, "review_id", np.arange(1, len(sample) + 1))
    contextual_sample = events[events.type == "Contextual"]
    if len(contextual_sample) > 20:
        contextual_sample = contextual_sample.sample(n=20, random_state=SEED)
    contextual_sample = contextual_sample.reset_index(drop=True)
    contextual_sample.insert(0, "review_id", np.arange(1, len(contextual_sample) + 1))
    audit_keys = ["review_id", "event", "type"]
    for audit_name, selection in [("visual_review.csv", sample), ("contextual_visual_review.csv", contextual_sample)]:
        audit_path = output / audit_name
        if audit_path.is_file():
            pd.testing.assert_frame_equal(pd.read_csv(audit_path)[audit_keys], selection[audit_keys], check_dtype=False)
    metrics.to_csv(output / "series.csv", index=False)
    events.to_csv(output / "events.csv", index=False)
    sample.to_csv(output / "review_sample.csv", index=False)
    contextual_sample.to_csv(output / "contextual_review_sample.csv", index=False)
    write_summary(metrics, events, output)
    write_plots(sample, plots, output)
    write_plots(contextual_sample, plots, output, prefix="contextual_review")
    examples = events.loc[~events.adjacent_gap & ~events.series_edge & events.type.isin(TYPES[:3])].copy()
    examples["is_test"] = examples.split == "test"
    examples["evidence"] = np.select(
        [examples.type == "Contextual", examples.type == "Collective"],
        [examples.phase_same_direction_fraction, examples.local_level_fraction],
        default=examples.global_max_abs_z,
    )
    examples = (examples.sort_values(["is_test", "evidence"], ascending=False)
                .drop_duplicates("type").sort_values("type").reset_index(drop=True))
    examples.insert(0, "review_id", np.arange(1, len(examples) + 1))
    examples.drop(columns=["is_test", "evidence"]).to_csv(output / "selected_examples.csv", index=False)
    write_plots(examples, plots, output, prefix="selected_examples")
    print(f"{dataset}: {len(metrics)} series, {len(events)} events → {output}")


def check_nab_taxi_context() -> None:
    """Read reviewed NAB evidence bounds and apply only the cloud local test."""
    taxi_path = "realKnownCause/nyc_taxi.csv"
    rows = pd.read_csv(ROOT / "data" / "nab" / "data" / taxi_path)
    timestamps = pd.to_datetime(rows["timestamp"], utc=True)
    rows["timestamp"] = timestamps.dt.as_unit("s").astype("int64")
    windows = pd.read_csv(ROOT / "eda" / "nab" / "windows.csv", dtype={
        "evidence_start_idx": "Int64", "evidence_end_idx": "Int64", "evidence_rows": "Int64",
    })
    windows = windows.loc[windows.file == taxi_path]
    rows["label"] = 0
    for window in windows.itertuples(index=False):
        start, end = window.evidence_start_idx, window.evidence_end_idx
        if (end - start + 1 != window.evidence_rows
                or timestamps.iloc[start] != pd.Timestamp(window.evidence_start_timestamp, tz="UTC")
                or timestamps.iloc[end] != pd.Timestamp(window.evidence_end_timestamp, tz="UTC")):
            raise ValueError(f"NAB taxi window {window.window}: timestamp and evidence row bounds differ")
        rows.loc[start:end, "label"] = 1
    series = prepare("nyc_taxi", "NAB", rows)
    normal = (series.labels == 0) & np.isfinite(series.values)
    global_scale = robust_scale(series.values[normal])
    for window in windows.loc[windows.type == "Contextual"].itertuples(index=False):
        local = local_evidence(series, normal, window.evidence_start_idx, window.evidence_end_idx + 1, global_scale)
        print(f"nyc_taxi w{window.window:02d}: {local['contextual_local_status']}, "
              f"typical={local['local_typical_fraction']:.2%}, "
              f"jumps={local['start_jump']:.3f}/{local['end_jump']:.3f}, "
              f"p99={local['local_normal_diff_p99']:.3f}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--nab-local-check", action="store_true", help="Check reviewed NAB taxi evidence, read-only.")
    if parser.parse_args().nab_local_check:
        check_nab_taxi_context()
    else:
        analyze(DATASET, read_microsoft())
