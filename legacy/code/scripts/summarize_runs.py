"""실험 요약: results/metrics/<run>.csv 의 TOTAL 행을 모아 표로 만든다.

    python scripts/summarize_runs.py seeds    # seed 반복: 모델별 평균 ± 표준편차
    python scripts/summarize_runs.py seeds ewma   # 같은 seed 반복을 --eval-tag ewma 평가 결과로
    python scripts/summarize_runs.py window   # 윈도우 길이 W ablation
    python scripts/summarize_runs.py smoothing  # 이상 점수 평활 (없음 / EWMA / 윈도우 평균)
    python scripts/summarize_runs.py pretrain   # UCR 사전학습 → NAB 추가 학습 (LSTM)
    python scripts/summarize_runs.py ablation   # latent, h, clipping, dropout, early stopping, 임계값 방식
    python scripts/summarize_runs.py extra      # h 3/6, dropout 0, 앙상블의 seed 반복 (기본 LSTM·LSTM-AE와 비교)
    python scripts/summarize_runs.py delay      # 탐지 지연 (분) + 경보 품질, 주요 모델

결과는 화면에 출력하고 results/metrics/summary_<종류>.csv 로도 저장한다.
"""
import sys

import pandas as pd

from src.utils import ROOT

METRICS = ROOT / "results" / "metrics"
MODELS = ["mlp", "rnn", "lstm", "lstm_ae"]
COLS = ["mae", "tp", "fp", "precision", "recall", "f1", "f1_random", "flag_rate", "vus_pr", "vus_roc",
        "pr_auc", "delay_median_min", "delay_random_min"]
SEEDS = [42, 1, 2, 3, 4]          # 42 = config 기본 seed (결과 이름에 seed 표시 없음)
WINDOWS = [24, 48, 96, 192]       # 48 = config 기본값 (결과 이름에 tag 없음)


def total(run):
    df = pd.read_csv(METRICS / f"{run}.csv")
    return df[df["file"] == "TOTAL"].iloc[0][[c for c in COLS if c in df]]


def seeds(eval_tag=""):
    rows, per_seed = [], []
    for m in MODELS:
        sfx = f"_{eval_tag}" if eval_tag else ""
        runs = {s: (m if s == 42 else f"{m}_seed{s}") + sfx for s in SEEDS}
        t = pd.DataFrame({s: total(r) for s, r in runs.items()}).T.astype(float)
        per_seed.append(t["vus_pr"].rename(m))
        row = {"model": m, "n_seeds": len(t)}
        for c in t:
            row[c] = f"{t[c].mean():.3f} ± {t[c].std(ddof=1):.3f}"
        rows.append(row)
    out = pd.DataFrame(rows)
    vus = pd.concat(per_seed, axis=1)
    print(out.to_string(index=False))
    print("\nVUS-PR by seed")
    print(vus.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nVUS-PR rank by seed (1 = best)")
    print(vus.rank(axis=1, ascending=False).astype(int).to_string())
    return out


def window():
    rows = []
    for m in MODELS:
        for w in WINDOWS:
            run = m if w == 48 else f"{m}_w{w}"
            rows.append({"model": m, "W": w, **total(run).astype(float).round(3).to_dict()})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def smoothing():
    rows = []
    for m in ["persistence", "moving_average", *MODELS, "lstm_untrained", "lstm_ae_untrained"]:
        for sm in ["none", "ewma", "mean"]:
            run = m if sm == "none" else f"{m}_{sm}"
            rows.append({"model": m, "smooth": sm, **total(run).astype(float).round(3).to_dict()})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    print("\nVUS-PR")
    print(out.pivot(index="model", columns="smooth", values="vus_pr")
          .loc[out["model"].unique(), ["none", "ewma", "mean"]].to_string())
    return out


def pretrain():
    """NAB만 학습 vs UCR 사전학습(+ 추가 학습). 평활 없음 / EWMA 각각 seed 평균 ± 표준편차."""
    variants = [("NAB only", "lstm", SEEDS)]
    for sub in ["all", "similar"]:
        variants += [(f"UCR {sub}, no fine-tuning", f"lstm_zs_{sub}", [42]),
                     (f"UCR {sub} + fine-tune (lr 1e-3)", f"lstm_pt_{sub}", SEEDS),
                     (f"UCR {sub} + fine-tune (lr 1e-4)", f"lstm_pt_{sub}_lr1e-4", SEEDS)]
    rows = []
    for label, base, seeds_ in variants:
        for sm in ["none", "ewma"]:
            sfx = "" if sm == "none" else "_ewma"
            runs = [(base if s == 42 else f"{base}_seed{s}") + sfx for s in seeds_]
            if not all((METRICS / f"{r}.csv").exists() for r in runs):
                continue
            t = pd.DataFrame([total(r) for r in runs]).astype(float)
            row = {"variant": label, "smooth": sm, "n": len(t)}
            for c in ["mae", "fp", "f1", "vus_pr", "vus_roc", "pr_auc"]:
                row[c] = f"{t[c].mean():.3f}" + (f" ± {t[c].std(ddof=1):.3f}" if len(t) > 1 else "")
            rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def ablation():
    """기본 설정 대비 하나씩 바꾼 실행 (seed 42). 평활 없음 / EWMA."""
    variants = [("lstm", "", "default (h 1, clip 1.0, dropout 0.2, early stopping)"),
                ("lstm", "_h3", "horizon h = 3"), ("lstm", "_h6", "horizon h = 6"),
                ("lstm", "_noclip", "no gradient clipping"), ("lstm", "_nodrop", "dropout 0"),
                ("lstm", "_noes", "no early stopping (100 epochs, last weights)"),
                ("lstm", "_meanstd", "threshold mean + 3 std"),
                ("lstm_ae", "", "default (latent 16)"),
                ("lstm_ae", "_latent8", "latent 8"), ("lstm_ae", "_latent32", "latent 32"),
                ("lstm_ae", "_meanstd", "threshold mean + 3 std")]
    rows = []
    for m, tag, label in variants:
        for sm in ["none", "ewma"]:
            run = m + tag + ("" if sm == "none" else "_ewma")
            if not (METRICS / f"{run}.csv").exists():
                continue
            rows.append({"model": m, "setting": label, "smooth": sm,
                         **total(run).astype(float).round(3).to_dict()})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def extra():
    """seed 5개 평균 ± 표준편차: 기본 LSTM / LSTM-AE 대비 h 3, h 6, dropout 0, 앙상블. 평활 없음 / EWMA."""
    bases = [("lstm", "LSTM (default)"), ("lstm_h3", "LSTM h = 3"), ("lstm_h6", "LSTM h = 6"),
             ("lstm_nodrop", "LSTM dropout 0"), ("lstm_ae", "LSTM-AE (default)"),
             ("ens_lstm+lstm_ae", "ensemble LSTM + LSTM-AE")]
    rows = []
    for base, label in bases:
        for sm in ["none", "ewma"]:
            sfx = "" if sm == "none" else "_ewma"
            runs = [(base if s == 42 else f"{base}_seed{s}") + sfx for s in SEEDS]
            have = [r for r in runs if (METRICS / f"{r}.csv").exists()]
            if not have:
                continue
            t = pd.DataFrame([total(r) for r in have]).astype(float)
            row = {"setting": label, "smooth": sm, "n": len(t)}
            for c in ["mae", "fp", "f1", "flag_rate", "vus_pr", "vus_roc", "pr_auc"]:
                if c not in t:          # 복원 기반·앙상블에는 MAE 없음
                    row[c] = "–"
                    continue
                row[c] = f"{t[c].mean():.3f} ± {t[c].std(ddof=1):.3f}" if len(t) > 1 else f"{t[c].iloc[0]:.3f}"
            rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


def delay():
    """주요 모델의 탐지 지연 중앙값(분)과 경보 품질. LSTM·LSTM-AE·앙상블은 seed 5개 평균 ± 표준편차."""
    models = [("persistence", [42]), ("moving_average", [42]), ("mlp", [42]), ("rnn", [42]),
              ("lstm", SEEDS), ("lstm_ae", SEEDS), ("ens_lstm+lstm_ae", SEEDS)]
    rows = []
    for m, seeds_ in models:
        for sm in ["none", "ewma"]:
            sfx = "" if sm == "none" else "_ewma"
            t = pd.DataFrame([total((m if s == 42 else f"{m}_seed{s}") + sfx) for s in seeds_]).astype(float)
            row = {"model": m, "smooth": sm, "n": len(t)}
            for c in ["delay_median_min", "delay_random_min", "tp", "fp", "precision", "recall", "f1", "vus_pr"]:
                row[c] = f"{t[c].mean():.3f} ± {t[c].std(ddof=1):.3f}" if len(t) > 1 else f"{t[c].iloc[0]:.3f}"
            rows.append(row)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else ""
    kinds = {"window": window, "smoothing": smoothing, "pretrain": pretrain, "ablation": ablation,
             "extra": extra, "delay": delay}
    if kind != "seeds" and kind not in kinds:
        sys.exit("usage: python scripts/summarize_runs.py seeds|window|smoothing|pretrain|ablation|extra|delay")
    extra = sys.argv[2] if kind == "seeds" and len(sys.argv) > 2 else ""
    df = seeds(extra) if kind == "seeds" else kinds[kind]()
    name = f"summary_{kind}" + (f"_{extra}" if extra else "")
    df.to_csv(METRICS / f"{name}.csv", index=False)
    print(f"\nsaved results/metrics/{name}.csv")
