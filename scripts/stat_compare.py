"""Post-hoc comparison: classical statistical detectors versus the finished P3 deep models.

Three causal statistical detectors are added and scored on the same series, labels,
thresholds and PR-AUC reducer as P3:

- rolling_z: |x_t - mean(x_{t-w..t-1})| / std(x_{t-w..t-1})            (point-oriented)
- stl_resid: STL fitted on normal train data gives a daily seasonal profile;
             the causal trend is the rolling median of the deseasonalized past;
             score is |residual| / (1.4826 * MAD of train STL residuals)
- rolling_stats: short window (w) mean/std versus the preceding 24h reference window,
             score = max(|mu_s - mu_r| / sd_r, |log(sd_s / sd_r)|)        (segment-oriented)

Each detector's window is picked once on synth_dev2 (mean of Point, Collective and
Contextual target PR-AUC); synth_eval2 is then scored once with that window.
This is exploratory and outside the preregistered family of 12 comparisons.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts import evaluate, fusion_v3 as fusion, hc_measure as hc
from scripts import p3_final as p3
from src.run import window_steps

OUT = ROOT / "results" / "stat_compare"
NEW = ("rolling_z", "stl_resid", "rolling_stats")
DL = ("lstm", "lstm_ae")
HYBRID = p3.FISHER
STAT_HYBRID = "stat_hybrid_fisher"
REFERENCE = ("moving_average", "segment_statistics", "calendar_median", "context_lstm_calendar")
LOADED = tuple(dict.fromkeys((*DL, *REFERENCE, *fusion.COMPOSITIONS["mixed"])))
GRID = ("2h", "12h", "24h")  # same horizons as the rest of SECANT
TYPES = {1: "Point", 2: "Collective", 3: "Contextual"}


def _train_mask(series):
    return (series.splits == "train") & (series.labels == 0)


def _floor(series):
    std = float(np.std(series.values[_train_mask(series)]))
    return 1e-3 * std if std > 0 else 1e-6


def rolling_z(series, w):
    past = pd.Series(series.values, dtype=float).shift(1).rolling(w, min_periods=w)
    mean, std = past.mean().to_numpy(), past.std(ddof=0).to_numpy()
    return np.abs(series.values - mean) / np.maximum(std, _floor(series))


def stl_resid(series, w, period):
    values = np.asarray(series.values, dtype=float)
    train = np.flatnonzero(series.splits == "train")
    fit = STL(values[train], period=period, robust=True).fit()
    phase = np.arange(len(values)) % period
    profile = pd.Series(fit.seasonal).groupby(phase[train]).mean().reindex(range(period)).fillna(0).to_numpy()
    deseason = values - profile[phase]
    trend = pd.Series(deseason).shift(1).rolling(w, min_periods=w).median().to_numpy()
    resid = deseason - trend
    fit_resid = resid[train][np.isfinite(resid[train])]
    mad = float(np.median(np.abs(fit_resid - np.median(fit_resid)))) if len(fit_resid) else 0.0
    scale = 1.4826 * mad if mad > 0 else _floor(series)
    return np.abs(resid) / scale


def rolling_stats(series, w, reference):
    x = pd.Series(series.values, dtype=float)
    short = x.rolling(w, min_periods=w)
    ref = x.shift(w).rolling(reference, min_periods=reference)
    mu_s, sd_s = short.mean().to_numpy(), short.std(ddof=0).to_numpy()
    mu_r, sd_r = ref.mean().to_numpy(), ref.std(ddof=0).to_numpy()
    floor = _floor(series)
    sd_r, sd_s = np.maximum(sd_r, floor), np.maximum(sd_s, floor)
    return np.maximum(np.abs(mu_s - mu_r) / sd_r, np.abs(np.log(sd_s / sd_r)))


def detector_score(name, entry, series, horizon):
    interval = float(entry["interval_minutes"])
    w = max(2, window_steps(horizon, interval))
    day = int(entry.get("period_daily") or window_steps("24h", interval))
    if name == "rolling_z":
        raw = rolling_z(series, w)
    elif name == "stl_resid":
        raw = stl_resid(series, max(w, 3), day)
    elif name == "rolling_stats":
        raw = rolling_stats(series, w, day)
    else:
        raise ValueError(name)
    raw = np.asarray(raw, dtype=float)
    raw[series.splits == "train"] = np.nan  # same convention as src.models.baseline_scores
    return w, raw


def load(dataset):
    config = hc.fit_config(dataset, LOADED, hc.SEEDS)
    return p3.read_data(dataset, p3.RESULTS, config)


def add_detector(data, name, horizon):
    for sid, (entry, series) in data.inputs.items():
        data.scores[sid, name, hc.SEEDS[0]] = detector_score(name, entry, series, horizon)


def add_stat_hybrid(data):
    for seed in hc.SEEDS:
        for case in fusion.calibrated_cases(data.inputs, data.scores, NEW, seed):
            data.scores[case.sid, STAT_HYBRID, seed] = (case.window, fusion.reduce_cases("fuse_fisher", case, {}))


def single(data, model, rq):
    row = p3.pair_estimate(data, (model,), rq)
    return dict(value=row["value"], ci95=row["ci95"], sources=row["sources"])


def pick_windows():
    data = load("synth_dev2")
    chosen, trace = {}, {}
    for name in NEW:
        trace[name] = {}
        for horizon in GRID:
            add_detector(data, name, horizon)
            values = [single(data, name, rq)["value"] for rq in TYPES]
            trace[name][horizon] = dict(zip(TYPES.values(), values), mean=float(np.mean(values)))
        chosen[name] = max(GRID, key=lambda h: trace[name][h]["mean"])
    return chosen, trace


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Register the new detectors as single-seed statistical scorers in the P3 reducers.
    p3.STATISTICAL = (*p3.STATISTICAL, *NEW)
    hc.BASELINES = (*hc.BASELINES, *NEW)  # fusion.component reads seed 0 for these
    chosen, trace = pick_windows()
    (OUT / "dev_window_choice.json").write_text(json.dumps(dict(chosen=chosen, trace=trace), indent=2))
    print("dev windows", chosen)

    os.environ["SECANT_OPEN_EVAL"] = "1"
    data = load(p3.SYNTH)
    for name in NEW:
        add_detector(data, name, chosen[name])
    add_stat_hybrid(data)

    rows = []
    models = (*NEW, STAT_HYBRID, *DL, HYBRID, *REFERENCE)
    for model in models:
        for rq, kind in TYPES.items():
            rows.append(dict(model=model, type=kind, **single(data, model, rq)))
    table = pd.DataFrame(rows)
    table.to_json(OUT / "pr_auc.json", orient="records", indent=2)

    contrasts = []
    for stat in (*NEW, STAT_HYBRID):
        for ref in (*DL, HYBRID):
            for rq, kind in TYPES.items():
                est = p3.pair_estimate(data, (stat, ref), rq, test=True)
                contrasts.append(dict(stat=stat, reference=ref, type=kind, stat_value=est["value"],
                                      ref_value=est["reference"], difference=est["difference"],
                                      ci95=est["ci95"], p=est.get("p"), sources=est["sources"]))
    pd.DataFrame(contrasts).to_json(OUT / "contrasts.json", orient="records", indent=2)

    # Event recall and normal FPR at the P3 alert line (99th percentile of normal val scores).
    p3.SCORERS = models
    frames = p3.point_frames(data, 0)
    recall = []
    for model in models:
        frame = frames[model][0]
        for rq, kind in TYPES.items():
            scoped = hc.scope_values(frame, rq, "Event Recall")["target"].groupby(level="source").mean()
            fpr = hc.scope_values(frame, rq, "FPR")["target"].groupby(level="source").mean()
            recall.append(dict(model=model, type=kind, event_recall=float(scoped.mean()),
                               fpr=float(fpr.mean())))
    pd.DataFrame(recall).to_json(OUT / "event_recall_fpr.json", orient="records", indent=2)
    print(table.pivot(index="model", columns="type", values="value").round(3))


if __name__ == "__main__":
    main()
