"""이상 판정: 이상 점수 → (선택) EWMA 평활 → 임계값 → 이상 여부.

흐름 (파일마다)
    1. val 구간(정상만 남긴 상태)의 점수로 임계값을 정한다
    2. test 구간의 점수가 임계값을 넘는 시점을 "이상"으로 판정한다

설정은 configs/default.yaml 의 detect 섹션.
"""
import numpy as np
import pandas as pd


def anomaly_score(kind, X, y, out):
    """모델 종류에 맞는 이상 점수. 반환 shape (N,)

    - forecast:    예측 오차 |y − ŷ|        (h > 1이면 h개 평균)
    - reconstruct: 복원 오차 |x − x̂|        (윈도우 W개 평균)
    """
    if kind == "forecast":
        return np.abs(y - out).mean(axis=1)
    if kind == "reconstruct":
        return np.abs(X - out).mean(axis=(1, 2))
    raise ValueError(f"unknown model kind '{kind}'")


def ewma(score, span):
    """지수가중 이동평균. 과거 값만 쓰는 인과적(causal) 평활이라 미래 정보가 섞이지 않는다.

    s_t = α·score_t + (1 − α)·s_{t−1},  α = 2 / (span + 1)  (pandas의 span 규칙)
    Hundman et al. (2018)이 예측 오차를 평활한 방식 (telemanom: ewm(span=...)).
    """
    return pd.Series(score).ewm(span=span, adjust=False).mean().to_numpy()


def window_mean(score, span):
    """직전 span개 점수의 평균 (인과적). LSTM-AE 점수가 윈도우 W개의 오차 평균인 것과 같은 모양 (우리 설계)."""
    return pd.Series(score).rolling(span, min_periods=1).mean().to_numpy()


def smooth(score, cfg_detect):
    """config의 detect.smooth.method에 따라 평활. none이면 그대로 반환."""
    sm = cfg_detect.get("smooth", {"method": "none"})
    if sm["method"] == "none":
        return score
    if sm["method"] == "ewma":
        return ewma(score, sm["span"])
    if sm["method"] == "mean":
        return window_mean(score, sm["span"])
    raise ValueError(f"unknown smoothing method '{sm['method']}'")


def fit_threshold(val_score, cfg_detect):
    """val 점수로 임계값을 정한다.

    - percentile: val 점수의 q번째 백분위수 (기본 99 → val 정상 시점의 1%만 넘음)
    - mean_std:   평균 + k × 표준편차
    """
    method = cfg_detect["threshold"]
    if method == "percentile":
        return float(np.percentile(val_score, cfg_detect["q"]))
    if method == "mean_std":
        return float(val_score.mean() + cfg_detect["k"] * val_score.std())
    raise ValueError(f"unknown threshold method '{method}'")


def detect(score, threshold):
    """점수가 임계값을 넘으면 True (이상)."""
    return score > threshold
