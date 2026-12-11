"""채점: 예측 지표(MAE/RMSE) + 이상 구간 단위 탐지 지표 + 임계값 없는 구간형 지표(VUS).

    python -m src.evaluate --model persistence
    python -m src.evaluate --model moving_average --config configs/default.yaml
    python -m src.evaluate --model lstm               # 먼저 python -m src.train --model lstm
    python -m src.evaluate --model lstm --untrained   # 학습하지 않은 LSTM (기준선)

출력
    results/metrics/<model>.csv          파일별 점수 + TOTAL(8개 파일 합계) 행
    results/figures/<model>/<file>.png   test 구간: 실제값·예측값 / 점수·임계값 / 이상 구간

1) 이상 구간 단위 Precision/Recall/F1 — Hundman et al. (KDD 2018) §4.1과 telemanom 구현을 따름
    - 판정 구간 확장: "이상" 판정 시점마다 앞뒤 buffer개를 붙인 뒤 연속 구간으로 묶음
      (telemanom의 error_buffer. 가까운 판정끼리 하나의 경보로 합쳐짐). buffer = evaluate.error_buffer
    - TP: 이상 구간(라벨 연속 덩어리)과 겹치는 판정 구간이 하나라도 있으면 그 이상 구간 1개
    - FN: 겹치는 판정 구간이 없는 이상 구간
    - FP: 어떤 이상 구간과도 겹치지 않는 판정 구간 하나당 1개
    - MAE/RMSE는 정규화된 값(z-score) 기준. 파일마다 값 크기가 달라 원래 단위로는 평균을 낼 수 없음

2) 무작위 판정 점검 (f1_random) — 보조 지표, 우리 설계
    - 모델과 같은 비율(flag_rate)로 무작위 판정 → 같은 규칙으로 채점, evaluate.random_reps 회 평균
    - 넓은 이상 구간에서는 한 점만 맞혀도 구간을 인정하는 규칙이 우연히 쉽게 높아진다는 점
      (Kim et al., AAAI 2022 §3.2)을 우리 데이터에서 확인하는 용도
    - 문헌이 권하는 기준선(학습하지 않은 모델, Kim et al. §4.1)은 --untrained 로 평가

3) VUS-PR / VUS-ROC (주 지표) — Paparrizos et al. (PVLDB 2022), src/vus.py
    - 임계값 없이, 라벨 경계에 buffer를 0 ~ 최대 길이까지 바꿔 가며 계산한 Range-AUC의 평균
    - 최대 buffer 길이 = find_length(파일 시계열) (저자 기본 규칙: 자기상관 주기)
    - vus_pr_random: 무작위 점수(균등분포)의 VUS-PR, evaluate.vus_random_reps 회 평균
    - 참고용으로 시점 단위 PR-AUC(pr_auc)와 그 무작위 기준(이상 시점 비율)도 함께 기록
    - TOTAL은 파일별 값의 평균 (파일마다 점수 크기가 달라 시점을 합쳐 계산하지 않음)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data import load_dataset
from src.detect import anomaly_score, detect, fit_threshold, smooth
from src.models import build_model
from src.utils import ROOT, load_config, segments, set_seed
from src.vus import find_length, range_auc_volume
from src.visualize import plot_detection

METRICS_DIR = ROOT / "results" / "metrics"
POINT_LABELS = ROOT / "data" / "raw" / "labels" / "combined_labels.json"
FIGURES_DIR = ROOT / "results" / "figures"


def safe_div(a, b):
    return a / b if b > 0 else 0.0


def prf(tp, fp, fn):
    p, r = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    return p, r, safe_div(2 * p * r, p + r)


def expand_predictions(pred, buffer):
    """판정 시점마다 앞뒤 buffer개를 붙인다 (telemanom error_buffer). 가까운 판정이 한 구간으로 합쳐짐."""
    pred = np.asarray(pred, dtype=bool)
    if buffer <= 0 or not pred.any():
        return pred
    return np.convolve(pred.astype(int), np.ones(2 * buffer + 1, dtype=int), mode="same") > 0


def event_metrics(pred, label, buffer=0):
    """이상 구간 단위 TP/FP/FN과 Precision/Recall/F1. pred·label은 같은 시점 순서의 bool 배열."""
    pred, label = expand_predictions(pred, buffer), np.asarray(label, dtype=bool)
    events = segments(label)
    tp = sum(pred[s:e].any() for s, e in events)
    fp = sum(not label[s:e].any() for s, e in segments(pred))
    fn = len(events) - tp
    p, r, f1 = prf(tp, fp, fn)
    return {"n_events": len(events), "tp": tp, "fp": fp, "fn": fn,
            "precision": p, "recall": r, "f1": f1}


def random_baseline(label, flag_rate, reps, rng, buffer=0):
    """모델과 같은 비율로 무작위 판정했을 때의 평균 TP/FP/FN (같은 채점 규칙)."""
    counts = [event_metrics(rng.random(len(label)) < flag_rate, label, buffer) for _ in range(reps)]
    return {k: float(np.mean([c[k] for c in counts])) for k in ("tp", "fp", "fn")}


def score_metrics(score, label, values, reps, rng):
    """임계값 없는 지표. 이상 시점이 없거나 전부 이상이면 계산할 수 없어 NaN.

    values: 파일 전체 시계열 (VUS 최대 buffer 길이를 find_length로 정할 때 사용)
    """
    nan = {k: np.nan for k in ("vus_pr", "vus_pr_random", "vus_roc", "pr_auc")}
    if label.all() or not label.any():
        return {**nan, "vus_window": 0, "pr_auc_random": float(label.mean())}
    window = find_length(values)
    vus_roc, vus_pr = range_auc_volume(label, score, window)
    vus_pr_random = np.mean([range_auc_volume(label, rng.random(len(label)), window)[1] for _ in range(reps)])
    return {"vus_pr": vus_pr, "vus_pr_random": float(vus_pr_random), "vus_roc": vus_roc,
            "vus_window": window,
            "pr_auc": float(average_precision_score(label, score)), "pr_auc_random": float(label.mean())}


_POINTS_CACHE = {}


def _points(file_name):
    import json
    if not POINT_LABELS.exists():
        return None
    if not _POINTS_CACHE:
        _POINTS_CACHE.update(json.loads(POINT_LABELS.read_text()))
    return np.array(_POINTS_CACHE.get(file_name, []), dtype="datetime64[ns]")


def detection_delays(pred, label, timestamps, file_name, buffer=0):
    """이상 구간마다 탐지 지연(분) = 첫 "이상" 판정 시각 − NAB 이상 시점. 놓친 구간은 제외 (우리 설계).

    - NAB 라벨 구간은 이상 시점(labels/combined_labels.json)을 가운데 둔 넓은 구간이라, 구간 시작이 아니라
      이상 시점을 기준으로 잰다. 구간 안에 이상 시점이 여러 개면 가장 이른 것.
    - 판정은 구간 단위 TP 규칙과 같은 범위 [구간 시작 − buffer, 구간 끝)에서 찾는다.
    - 음수 = 이상 시점보다 먼저 경보 (NAB 채점도 구간 안의 이른 탐지를 높게 침, Lavin & Ahmad 2015)
    """
    points = _points(file_name)
    if points is None:
        return []
    ts = np.asarray(timestamps, dtype="datetime64[ns]")
    pred = np.asarray(pred, dtype=bool)
    delays = []
    for s, e in segments(label):
        inside = points[(points >= ts[s]) & (points <= ts[e - 1])]
        if len(inside) == 0:
            continue
        flags = np.flatnonzero(pred[max(0, s - buffer):e])
        if len(flags) == 0:
            continue
        first = ts[max(0, s - buffer) + flags[0]]
        delays.append(float((first - inside.min()) / np.timedelta64(1, "m")))
    return delays


def forecast_metrics(y, y_hat):
    err = y - y_hat
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean()))}


def evaluate_file(model, f, cfg, rng):
    """파일 하나: val로 임계값 → test 판정 → 점수 계산. 그림에 필요한 배열도 함께 반환."""
    (Xv, yv, _), (Xt, yt, tt) = f["val"], f["test"]
    if hasattr(model, "scores"):        # 점수를 직접 내는 객체 (src/ensemble.py)
        score_v, score_t = model.scores(f, cfg)
        out_t = None
    else:
        out_v, out_t = model.predict(Xv), model.predict(Xt)
        score_v = smooth(anomaly_score(model.kind, Xv, yv, out_v), cfg["detect"])
        score_t = smooth(anomaly_score(model.kind, Xt, yt, out_t), cfg["detect"])
    threshold = fit_threshold(score_v, cfg["detect"])
    pred = detect(score_t, threshold)
    label = f["label"][tt]

    row = {"file": Path(f["name"]).stem}
    if model.kind == "forecast":
        row.update(forecast_metrics(yt, out_t))
    ev = cfg["evaluate"]
    flag_rate = float(pred.mean())
    row.update(threshold=threshold, **event_metrics(pred, label, ev["error_buffer"]), flag_rate=flag_rate)
    rand = random_baseline(label, flag_rate, ev["random_reps"], rng, ev["error_buffer"])
    row["f1_random"] = prf(rand["tp"], rand["fp"], rand["fn"])[2]
    row.update({f"_rand_{k}": v for k, v in rand.items()})   # TOTAL 계산용 (CSV에는 안 씀)
    row.update(score_metrics(score_t, label, f["values"], ev["vus_random_reps"], rng))
    delays = detection_delays(pred, label, f["timestamp"][tt], f["name"], ev["error_buffer"])
    row["delay_median_min"] = float(np.median(delays)) if delays else np.nan
    row["_delays"] = delays                                    # TOTAL 계산용 (CSV에는 안 씀)
    # 무작위 기준: 같은 flag_rate로 무작위 판정했을 때의 지연 (넓은 구간에서는 우연히 일찍 "탐지"되기 쉬움)
    # 다른 무작위 기준선의 난수 순서를 바꾸지 않도록 별도 생성기 사용 (우리 설계)
    rr = np.random.default_rng(cfg["seed"])
    rand_delays = []
    for _ in range(ev["random_reps"]):
        rand_delays += detection_delays(rr.random(len(label)) < flag_rate, label, f["timestamp"][tt],
                                        f["name"], ev["error_buffer"])
    row["_rand_delays"] = rand_delays
    arrays = dict(t=tt, y=yt, out=out_t, score=score_t, threshold=threshold, pred=pred, label=label)
    return row, arrays


def total_row(rows):
    """8개 파일 합계: TP/FP/FN은 더해서 P/R/F1 계산(무작위 기준선도 같은 방식), 나머지는 파일 평균."""
    df = pd.DataFrame(rows)
    tp, fp, fn = (int(df[c].sum()) for c in ("tp", "fp", "fn"))
    p, r, f1 = prf(tp, fp, fn)
    total = {"file": "TOTAL", "n_events": int(df["n_events"].sum()),
             "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1,
             "flag_rate": df["flag_rate"].mean()}
    total["f1_random"] = prf(*(df[f"_rand_{k}"].sum() for k in ("tp", "fp", "fn")))[2]
    for c in ("mae", "rmse", "vus_pr", "vus_pr_random", "vus_roc", "pr_auc", "pr_auc_random"):
        if c in df:
            total[c] = df[c].mean()
    if "_delays" in df:     # 탐지 지연: 모든 파일의 탐지된 구간을 모아 중앙값 (파일 평균 아님)
        d = [x for ds in df["_delays"] for x in ds]
        total["delay_median_min"] = float(np.median(d)) if d else np.nan
        d = [x for ds in df["_rand_delays"] for x in ds]
        total["delay_random_min"] = float(np.median(d)) if d else np.nan
    return total


def load_models(model_name, cfg, untrained=False, seed=None, tag=""):
    """파일 이름 → 평가할 모델을 돌려주는 함수.

    - 학습이 필요 없는 모델(persistence 등): 모든 파일에 같은 모델
    - 학습한 모델: results/checkpoints/<run>/<file>.pt 를 불러옴 (python -m src.train 먼저 실행)
    - untrained=True: 학습하지 않은(무작위 초기화) 같은 구조의 모델 — Kim et al. (AAAI 2022) §4.1 기준선
    """
    import torch
    from src.train import ckpt_path, run_name

    d = cfg["data"]
    seed = cfg["seed"] if seed is None else seed
    probe = build_model(model_name, window=d["window"], horizon=d["horizon"])
    if not probe.trainable:
        if untrained:
            raise ValueError(f"'{model_name}' has no weights; --untrained applies to trainable models.")
        return lambda name: probe
    def get(name):
        set_seed(seed)
        model = build_model(model_name, window=d["window"], horizon=d["horizon"], **cfg["model"])
        if not untrained:
            path = ckpt_path(run_name(model_name, cfg, seed, tag=tag), name)
            if not path.exists():
                raise FileNotFoundError(f"{path.relative_to(ROOT)} not found. "
                                        f"run: python -m src.train --model {model_name}"
                                        + (f" --tag {tag}" if tag else ""))
            model.load_state_dict(torch.load(path, map_location="cpu"))
        return model
    return get


def run(model_name, cfg, untrained=False, seed=None, tag="", eval_tag=""):
    from src.train import run_name

    seed = cfg["seed"] if seed is None else seed
    get_model = load_models(model_name, cfg, untrained, seed, tag)
    run = run_name(model_name, cfg, seed, untrained, tag) + (f"_{eval_tag}" if eval_tag else "")
    return evaluate_all(get_model, run, cfg)


def evaluate_all(get_model, run, cfg):
    """get_model(파일 이름) → 모델(또는 점수 객체)로 8개 파일을 평가하고 results/metrics/<run>.csv 저장."""
    set_seed(cfg["seed"])

    fig_dir = FIGURES_DIR / run
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    rows = []
    for name, f in load_dataset(cfg).items():
        model = get_model(name)
        row, arrays = evaluate_file(model, f, cfg, rng)
        rows.append(row)
        plot_detection(f, arrays, model.kind, title=f"{run} | {row['file']}",
                       path=fig_dir / f"{row['file']}.png")

    df = pd.DataFrame(rows + [total_row(rows)])
    cols = ["file", "mae", "rmse", "threshold", "n_events", "tp", "fp", "fn",
            "precision", "recall", "f1", "f1_random", "flag_rate",
            "vus_pr", "vus_pr_random", "vus_roc", "vus_window", "pr_auc", "pr_auc_random",
            "delay_median_min", "delay_random_min"]
    df = df[[c for c in cols if c in df]]
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out = METRICS_DIR / f"{run}.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    return df, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--untrained", action="store_true",
                        help="학습하지 않은(무작위 초기화) 모델로 평가 (Kim et al. 2022 §4.1 기준선)")
    parser.add_argument("--seed", type=int, default=None, help="체크포인트/초기화 seed. 기본값: config의 seed")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config 덮어쓰기 (학습 때와 같은 값을 줘야 함), 예: model.revin=false")
    parser.add_argument("--tag", default="", help="학습 때 붙인 --tag")
    parser.add_argument("--eval-tag", default="",
                        help="평가 설정만 바꿀 때 결과 이름에 붙일 표시, 예: --set detect.smooth.method=ewma --eval-tag ewma")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    df, out = run(args.model, cfg, args.untrained, args.seed, args.tag, args.eval_tag)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nsaved {out.relative_to(ROOT)}  and  results/figures/{out.stem}/")
