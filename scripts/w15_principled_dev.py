"""W15: principle-first score checks on synth_dev only (no synth_eval access).

Part A  LSTM-AE: endpoint reconstruction error vs latent distance (Mahalanobis, kNN) from
        clean train-window latents. Same model settings as E2 (12h window, 2 layers,
        hidden 32, latent 8, dropout 0.1), retrained per source and seed; untrained control.
Part B  Calendar baseline variants (no training): original, trend-following offset,
        two-sided variance test on calendar residuals, persistence aggregation.

Every score follows the E2 evaluation path: 2h aggregation (min 4 steps), val-normal 99th
percentile thresholds, test rows before development_stop, per-subtype PR-AUC and event
recall, source-level macro average and source bootstrap.
"""

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.metrics import evaluate  # noqa: E402
from src.data import calendar_slots, load_series, window_ends  # noqa: E402
from src.models import baseline_scores  # noqa: E402
from src.run import window_steps  # noqa: E402
from src.scoring import fit_thresholds  # noqa: E402
from src.train import Settings, WindowBatches, fit  # noqa: E402

DATASET = "synth_dev"
DATA = ROOT / "data/eval" / DATASET
OUT = ROOT / "results/w15"
SEEDS = (0, 1, 2)


def members():
    manifest = json.loads((DATA / "manifest.json").read_text())
    groups = {}
    for entry in manifest["series"]:
        groups.setdefault(entry["fit_group"], []).append(entry)
    return groups


# ---------------------------------------------------------------- Part A: LSTM-AE
def ae_job(args):
    group, entries, seed, untrained = args
    torch.set_num_threads(1)
    interval = float(entries[0]["interval_minutes"])
    window = window_steps("12h", interval)
    settings = Settings(window=window, hidden=32, layers=2, dropout=0.1, latent=8, seed=seed,
                        device="cpu", epochs=40, patience=5, train_cap=5000)
    first = load_series(DATA / "series" / f"{entries[0]['series_id']}.csv")
    result = fit(first, "lstm_ae", settings, untrained=untrained)
    model = result.model.eval()

    def encode(series, ends):
        batches = WindowBatches(series, "lstm_ae", settings, fitting=False)
        latents, errors = [], []
        with torch.inference_mode():
            for chunk in torch.as_tensor(ends).split(512):
                inputs, target, _ = batches.batch(chunk)
                _, (hidden, _) = model.encoder(inputs)
                latents.append(hidden[-1].numpy())
                errors.append((model(inputs)[:, -1] - target[:, -1]).square().numpy())
        return np.concatenate(latents), np.concatenate(errors)

    train_ends = window_ends(first, window, reconstruction=True, fit_split="train")
    if len(train_ends) > 5000:
        train_ends = np.random.default_rng(seed).choice(train_ends, 5000, replace=False)
    reference, _ = encode(first, train_ends)
    mu = reference.mean(0)
    cov = np.cov(reference, rowvar=False)
    cov += np.eye(len(mu)) * 1e-3 * np.trace(cov) / len(mu)
    precision = np.linalg.inv(cov)
    scale = reference.std(0) + 1e-6
    ref_std = (reference - mu) / scale

    rows = {}
    for entry in entries:
        sid = entry["series_id"]
        series = load_series(DATA / "series" / f"{sid}.csv")
        ends = window_ends(series, window, reconstruction=True)
        ends = ends[series.splits[ends] != "train"]
        latent, error = encode(series, ends)
        centered = latent - mu
        maha = np.einsum("ij,jk,ik->i", centered, precision, centered)
        standardized = (latent - mu) / scale
        knn = np.empty(len(standardized))
        ref_t = torch.as_tensor(ref_std)
        for i in range(0, len(standardized), 1024):
            d = torch.cdist(torch.as_tensor(standardized[i:i + 1024]), ref_t)
            knn[i:i + 1024] = d.topk(10, largest=False).values.mean(1).numpy()
        out = {}
        for name, values in (("recon_end", error), ("latent_maha", maha), ("latent_knn", knn)):
            raw = np.full(len(series.values), np.nan)
            raw[ends] = values
            out[name] = raw
        rows[sid] = out
    tag = "untrained" if untrained else "trained"
    return group, seed, tag, window, rows, {"best_epoch": result.best_epoch, "seconds": result.seconds}


# ---------------------------------------------------------------- Part B: calendar
def calendar_parts(series):
    """Signed normalized residual and per-slot robust scale, exactly as calendar_median."""
    values = pd.Series(series.values, dtype=float)
    times = series.timestamps
    slots = calendar_slots(times)
    keys = pd.DataFrame({"day": times.day_of_week, "time": slots, "value": values})
    normal_train = (series.splits == "train") & (series.labels == 0)
    train = keys[normal_train]
    exact = train.groupby(["day", "time"])["value"].median()
    by_time = train.groupby("time")["value"].median()
    prediction = exact.reindex(pd.MultiIndex.from_arrays([keys.day, keys.time])).to_numpy()
    fallback = by_time.reindex(slots).fillna(train["value"].median()).to_numpy()
    prediction = np.where(np.isfinite(prediction), prediction, fallback)
    residual = values.to_numpy() - prediction
    fit_residual = pd.Series(np.abs(residual)[normal_train], index=slots[normal_train])
    per_slot = fit_residual.groupby(level=0).median().reindex(slots).to_numpy()
    overall = float(fit_residual.median())
    scale = np.where(per_slot > 0, 1.4826 * per_slot, 1.4826 * overall if overall > 0 else 1.0)
    return residual, scale, normal_train


def calendar_scores(series, interval):
    residual, scale, normal_train = calendar_parts(series)
    n = max(4, window_steps("2h", interval))
    out = {"cal": np.abs(residual) / scale}
    for label, days in (("cal_trend1d", 1), ("cal_trend7d", 7)):
        steps = int(math.ceil(days * 1440 / interval))
        offset = pd.Series(residual).rolling(steps, min_periods=steps // 2).median().shift(1)
        # Before enough history exists, no offset (the train split is never scored).
        offset = offset.fillna(0).to_numpy()
        out[label] = np.abs(residual - offset) / scale
    z = residual / scale
    variance = pd.Series(z ** 2).rolling(n, min_periods=n).mean().to_numpy()
    # 0.01 floor = residual spread of 0.1 robust units; keeps all-flat train windows finite.
    reference = np.nanmedian(variance[normal_train])
    ratio = np.log((variance + 0.01) / (reference + 0.01))
    out["var_two_sided"] = np.abs(ratio)
    out["var_up_only"] = np.maximum(ratio, 0)
    out["var_down_only"] = np.maximum(-ratio, 0)
    return out


# ---------------------------------------------------------------- evaluation
def aggregations(raw, steps):
    s = pd.Series(raw, dtype=float)
    ok = s.notna()
    return pd.DataFrame({
        "point": s,
        "window_mean": s.rolling(steps, min_periods=1).mean().where(ok),
        "persist": s.rolling(steps, min_periods=1).quantile(1 / 3).where(ok),
    })


def evaluate_series(series, entry, events, raw, model, seed, extra=None):
    interval = float(entry["interval_minutes"])
    steps = max(4, window_steps("2h", interval))
    wmax = window_steps("24h", interval)
    frame = aggregations(raw, steps)
    cutoffs = fit_thresholds(frame, series, post_window=wmax)
    rows_idx = np.arange(len(series.values))
    test_sel = (series.splits == "test") & (rows_idx < int(entry["development_stop"]))
    test_events = [e for e in events if test_sel[e.start]]
    out = []
    for agg in frame:
        score = frame[agg].to_numpy()
        threshold = cutoffs[agg]
        finite = np.isfinite(score)
        alerts = score >= threshold if threshold is not None else np.zeros(len(score), bool)
        groups = {}
        for e in test_events:
            groups.setdefault(e.subtype, []).append(e)
        for subtype, group in groups.items():
            positive = np.zeros(len(score), bool)
            for e in group:
                positive[e.start:e.stop] = True
            keep = test_sel & finite & ((series.labels == 0) | positive)
            if not (keep & positive).any():
                raise ValueError(f"{entry['series_id']}/{model}/{agg}: no scored positives")
            metric = evaluate(positive[keep].astype(int), score[keep],
                              threshold=threshold if threshold is not None else np.finfo(float).max)
            recall = np.mean([alerts[e.start:e.stop].any() for e in group])
            normal = keep & ~positive
            out.append(dict(model=model, seed=seed, aggregation=agg, series_id=entry["series_id"],
                            source=entry["source"], subtype=subtype, events=len(group),
                            pr_auc=metric["PR-AUC"], event_recall=recall,
                            fpr=float((alerts & normal).sum() / max(1, normal.sum())), **(extra or {})))
    return out


def read_events():
    frame = pd.read_csv(DATA / "events.csv", keep_default_na=False)
    return {sid: list(g.itertuples(index=False)) for sid, g in frame.groupby("series_id")}


def saved_scores(model, window, seed):
    path = ROOT / f"results/scores/{DATASET}/{model}/w{window}/seed{seed}.parquet"
    frame = pd.read_parquet(path)
    return {sid: g.raw.to_numpy() for sid, g in frame.groupby("series_id")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    groups = members()
    events = read_events()
    entries = {e["series_id"]: e for es in groups.values() for e in es}
    series_cache = {sid: load_series(DATA / "series" / f"{sid}.csv") for sid in entries}
    rows = []

    # Part B and references (no training)
    for sid, entry in entries.items():
        series = series_cache[sid]
        interval = float(entry["interval_minutes"])
        for name, raw in calendar_scores(series, interval).items():
            raw = raw.copy()
            raw[series.splits == "train"] = np.nan
            rows += evaluate_series(series, entry, events.get(sid, []), raw, name, 0)
        # sanity: our "cal" must equal the saved calendar_median raw score
        original = baseline_scores("calendar_median", series, 4)
        mine = calendar_scores(series, interval)["cal"]
        mask = np.isfinite(original)
        assert np.allclose(original[mask], mine[mask]), sid
    # saved references: LSTM (12h), segment statistics (2h, as in E2), LSTM-AE saved (12h)
    for model, horizon in (("lstm", "12h"), ("segment_statistics", "2h"), ("lstm_ae", "12h")):
        seeds = (0,) if model == "segment_statistics" else SEEDS
        for seed in seeds:
            cache = {}
            for sid, entry in entries.items():
                window = window_steps(horizon, float(entry["interval_minutes"]))
                if window not in cache:
                    cache[window] = saved_scores(model, window, seed)
                rows += evaluate_series(series_cache[sid], entry, events.get(sid, []),
                                        cache[window][sid], f"saved_{model}", seed)

    # Part A
    jobs = [(g, es, s, u) for g, es in sorted(groups.items()) for s in SEEDS for u in (False, True)]
    fit_log = []
    with ProcessPoolExecutor(args.workers) as pool:
        for group, seed, tag, window, scored, info in pool.map(ae_job, jobs):
            fit_log.append(dict(group=group, seed=seed, tag=tag, window=window, **info))
            for sid, scores in scored.items():
                for name, raw in scores.items():
                    model = f"ae_{name}" + ("_untrained" if tag == "untrained" else "")
                    rows += evaluate_series(series_cache[sid], entries[sid], events.get(sid, []),
                                            raw, model, seed)
            print(f"done {group} seed{seed} {tag} W{window} {info}", flush=True)
    pd.DataFrame(fit_log).to_csv(OUT / "ae_fits.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "per_series.csv", index=False)
    print("rows", len(rows))


if __name__ == "__main__":
    main()
