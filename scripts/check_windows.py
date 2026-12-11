"""Print window coverage, paired validation fits and optional timing checks as Markdown."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.check_contract import manifest_entries
from src.data import load_series, window_ends


DATASETS = ("synth_eval", "real_nab", "real_microsoft")
HORIZONS = (("2h", 120), ("12h", 720), ("24h", 1440))
MAX_WINDOW = 96
COMPARISON = ("app1-01", "app1-05", "api-01", "machine-01")


def table(headers, rows):
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |")
    print()


def series_entries(root):
    for dataset in DATASETS:
        folder = root / dataset
        entries = manifest_entries(json.loads((folder / "manifest.json").read_text()))
        for series_id, entry in sorted(entries.items()):
            yield dataset, series_id, float(entry["interval_minutes"]), folder / "series" / f"{series_id}.csv"


def horizon_windows(interval, *, bounded):
    raw = [math.ceil(minutes / interval) for _, minutes in HORIZONS]
    return [min(MAX_WINDOW, window) for window in raw] if bounded else raw


def count_windows(series, window):
    return tuple(
        tuple(len(window_ends(series, window, reconstruction=reconstruction, fit_split=split))
              for split in ("train", "val"))
        for reconstruction in (False, True)
    )


def coverage_problem(counts, max_run):
    reasons = []
    if any(train == 0 for train, _ in counts):
        reasons.append(f"train 최장 정상 구간 {max_run}시점")
    if any(val == 0 for _, val in counts):
        reasons.append("입력 이력이 있는 정상 검증 끝점 없음")
    return ", ".join(reasons)


def coverage(root):
    print("## 창 길이 변환\n")
    entries = list(series_entries(root))
    table(("간격(분)", "상한 적용 전 W", "적용 후 W", "적용 후 시간(분)"), (
        (f"{interval:g}", "/".join(map(str, horizon_windows(interval, bounded=False))),
         "/".join(map(str, horizon_windows(interval, bounded=True))),
         "/".join(f"{window * interval:g}" for window in horizon_windows(interval, bounded=True)))
        for interval in sorted({entry[2] for entry in entries})
    ))
    print("## 후보별 가능성\n")
    print("각 칸은 W · 예측 학습/검증 · 복원 학습/검증입니다.\n")
    groups = defaultdict(list)
    uncapped_missing = []
    totals = defaultdict(lambda: [0, 0, 0])
    for dataset, series_id, interval, path in entries:
        series = load_series(path)
        normal_train = (series.splits == "train") & (series.labels == 0)
        boundaries = np.flatnonzero(np.diff(np.r_[False, normal_train, False]))
        max_run = int(np.max(boundaries[1::2] - boundaries[::2]))
        bounded = horizon_windows(interval, bounded=True)
        raw = horizon_windows(interval, bounded=False)
        counts = {window: count_windows(series, window) for window in set(bounded + raw)}
        for (name, _), window in zip(HORIZONS, raw):
            if reason := coverage_problem(counts[window], max_run):
                counts_text = ", ".join(f"{train}/{val}" for train, val in counts[window])
                uncapped_missing.append((dataset, series_id, name, window, counts_text, reason))
        cells = []
        for index, window in enumerate(bounded):
            cell = f"{window} · " + " · ".join(f"{train}/{val}" for train, val in counts[window])
            if reason := coverage_problem(counts[window], max_run):
                cell += f" ({reason})"
                totals[dataset][index] += 1
            cells.append(cell)
        groups[dataset].append((series_id, f"{interval:g}", *cells))

    table(("데이터", "계열 수", "불가 2h", "불가 12h", "불가 24h"), (
        (dataset, len(rows), *totals[dataset]) for dataset, rows in groups.items()
    ))
    for dataset, rows in groups.items():
        print(f"### {dataset}\n")
        table(("계열", "간격(분)", *(name for name, _ in HORIZONS)), rows)
    print("### 상한 적용 전 불가능한 경우\n")
    if uncapped_missing:
        table(("데이터", "계열", "후보", "W", "예측, 복원 학습/검증", "원인"), uncapped_missing)
    else:
        print("0건\n")


def comparison(root):
    import torch

    from src.models import RECONSTRUCTION
    from src.train import Settings, WindowBatches, _validation, fit

    data = {series_id: load_series(root / "real_microsoft" / "series" / f"{series_id}.csv")
            for series_id in COMPARISON}
    counts, losses = [], []
    for series_id, series in data.items():
        normal_val = (series.splits == "val") & (series.labels == 0)
        outside_val = np.r_[0, np.cumsum(~normal_val)]
        anomalies = np.r_[0, np.cumsum(series.labels == 1)]
        for name in ("mlp", "mlp_ae"):
            reconstruction = name in RECONSTRUCTION
            for window in (24, 48, 96):
                ends = window_ends(series, window, reconstruction=reconstruction, fit_split="val")
                starts = ends - window + int(reconstruction)
                old_count = np.count_nonzero(outside_val[ends + 1] == outside_val[starts])
                dirty = np.count_nonzero(anomalies[ends + int(reconstruction)] > anomalies[starts])
                counts.append((series_id, name, window, old_count, len(ends), dirty))
                settings = Settings(window=window)
                results = [fit(series, name, settings, mask_val_history=mask) for mask in (False, True)]
                raw = WindowBatches(series, name, settings, fitting=False)
                raw_b = _validation(results[1].model, raw, torch.as_tensor(ends), settings.batch_size)["val_loss"]
                losses.append((series_id, name, window, results[0].val_windows,
                               *(f"{result.best_epoch} / {result.best_validation['val_loss']:.6f}"
                                 for result in results), f"{raw_b:.6f}"))
    print("## 규칙 전후 비교\n")
    table(("계열", "모델", "W", "이전 val", "새 val", "이상 입력이 있는 새 val"), counts)
    print("## 검증 방식 비교\n")
    table(("계열", "모델", "W", "val 창 수", "(a) epoch / MSE", "(b) epoch / MSE", "(b) 원본 MSE"), losses)


def budget(root):
    import torch

    from src.train import Settings, fit

    largest = {}
    for _, series_id, interval, path in series_entries(root):
        if MAX_WINDOW not in horizon_windows(interval, bounded=True):
            continue
        series = load_series(path)
        for reconstruction, (train, val) in zip((False, True), count_windows(series, MAX_WINDOW)):
            size = min(train, 5000) + val
            if train and val and (reconstruction not in largest or size > largest[reconstruction][0]):
                largest[reconstruction] = (size, series_id, series)
    results = []
    models = [("rnn", "cpu", False), ("lstm_ae", "cpu", True)]
    if torch.backends.mps.is_available():
        models.append(("lstm_ae", "mps", True))
    for name, device, reconstruction in models:
        _, series_id, series = largest[reconstruction]
        result = fit(series, name, Settings(window=MAX_WINDOW, device=device), time_limit=60)
        results.append((series_id, name, device, MAX_WINDOW, result.train_windows,
                        result.val_windows, len(result.history), result.stop_reason, f"{result.seconds:.2f}"))
    print("## W=96 계산 예산 재측정\n")
    table(("계열", "모델", "장치", "W", "학습 창", "val 창", "epoch", "종료", "초"), results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "eval")
    parser.add_argument("--compare", action="store_true", help="also run the paired validation fits")
    parser.add_argument("--budget", action="store_true", help="also time the largest bounded W=96 fits")
    args = parser.parse_args()
    coverage(args.data_root)
    if args.compare or args.budget:
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    if args.compare:
        comparison(args.data_root)
    if args.budget:
        budget(args.data_root)


if __name__ == "__main__":
    main()
