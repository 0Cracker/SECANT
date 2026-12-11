"""데이터 파이프라인: NAB CSV/라벨 로드, 시간순 분할, 정규화, 슬라이딩 윈도우 생성.

    python -m src.data --config configs/default.yaml   # 파일별 윈도우 개수 확인
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.utils import ROOT, load_config

RAW_DIR = ROOT / "data" / "raw"
LABEL_FILE = RAW_DIR / "labels" / "combined_windows.json"


def load_windows():
    """내려받은 파일별 이상 구간을 읽는다.

    반환: {'realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv': [(시작, 끝), ...], ...}
          시작·끝은 pd.Timestamp. data/raw/ 에 CSV가 있는 파일만 포함한다.
    """
    windows = json.loads(LABEL_FILE.read_text())
    return {name: [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in wins]
            for name, wins in sorted(windows.items())
            if (RAW_DIR / name).exists()}


def load_series(name):
    """NAB CSV 하나를 DataFrame(timestamp, value)으로 읽는다."""
    return pd.read_csv(RAW_DIR / name, parse_dates=["timestamp"])


def anomaly_mask(df, wins):
    """각 시점이 이상 구간 안에 있으면 True인 bool Series."""
    mask = pd.Series(False, index=df.index)
    for start, end in wins:
        mask |= df["timestamp"].between(start, end)
    return mask


def make_windows(values, start, end, W, h, valid=None):
    """예측 시점 t가 [start, end) 안에 있는 슬라이딩 윈도우를 만든다.

    입력 = values[t-W : t], 정답 = values[t : t+h]
    valid(bool 배열)가 주어지면 입력·정답이 모두 valid인 윈도우만 남긴다 (이상 구간 마스킹).
    반환: X (N, W, 1), y (N, h), t (N,)  — t는 각 윈도우의 예측 시점 인덱스
    """
    ts = np.arange(max(start, W), end - h + 1)
    if valid is not None:
        ts = ts[[valid[t - W:t + h].all() for t in ts]]
    X = np.array([values[t - W:t] for t in ts], dtype=np.float32).reshape(-1, W, 1)
    y = np.array([values[t:t + h] for t in ts], dtype=np.float32).reshape(-1, h)
    return X, y, ts


def load_file(name, wins, cfg):
    """파일 하나를 방법 A로 나누고, train 통계로 정규화한 뒤 split별 윈도우를 만든다.

    - train·val: 이상 구간에 걸친 윈도우는 제외 (정상 패턴만 학습, 임계값도 정상 오차로 계산)
    - test: 모든 윈도우 사용. label은 채점에만 쓴다
    """
    d = cfg["data"]
    df = load_series(name)
    values = df["value"].to_numpy(dtype=np.float64)
    label = anomaly_mask(df, wins).to_numpy()
    normal = ~label
    n = len(values)
    train_end, val_end = int(n * d["split"][0]), int(n * d["split"][1])

    # 정규화 통계는 train 구간의 정상 시점에서만 계산 (test 정보 누수 방지)
    train_normal = values[:train_end][normal[:train_end]]
    mean, std = train_normal.mean(), train_normal.std() + 1e-8
    z = (values - mean) / std

    W, h = d["window"], d["horizon"]
    return {
        "name": name,
        "timestamp": df["timestamp"].to_numpy(),
        "values": z,            # 정규화된 전체 시계열
        "label": label,         # 시점별 이상 여부
        "mean": mean, "std": std,
        "train_end": train_end, "val_end": val_end,
        "train": make_windows(z, 0, train_end, W, h, valid=normal),
        "val": make_windows(z, train_end, val_end, W, h, valid=normal),
        "test": make_windows(z, val_end, n, W, h),
    }


def load_dataset(cfg):
    """config의 파일 목록 전체를 읽는다. 반환: {파일 이름: load_file 결과}"""
    windows = load_windows()
    return {name: load_file(name, windows[name], cfg) for name in cfg["data"]["files"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    cfg = load_config(parser.parse_args().config)

    for name, f in load_dataset(cfg).items():
        counts = "  ".join(f"{s} {len(f[s][2]):>5}" for s in ("train", "val", "test"))
        print(f"{name.split('/')[1]:<42} {counts}  test 이상 시점 {f['label'][f['test'][2]].sum():>4}")
