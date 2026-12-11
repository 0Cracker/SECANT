"""UCR Time Series Anomaly Archive (Wu & Keogh, TKDE 2021) 로드 — 사전학습용.

    data/raw/ucr/files/NNN_UCR_Anomaly_<이름>_<학습구간끝>_<이상시작>_<이상끝>.txt  (250개)

파일 이름의 학습구간끝 이전은 이상이 없음이 보장된 구간이다. 사전학습에는 이 구간만 쓴다
(이상 구간을 학습하면 이상도 잘 예측하게 되어 탐지에 불리).
다운로드: scripts/download_ucr.py
"""
import re

import numpy as np

from src.data import make_windows
from src.utils import ROOT

UCR_DIR = ROOT / "data" / "raw" / "ucr" / "files"
NAME_RE = re.compile(r"^(\d+)_UCR_Anomaly_(.+)_(\d+)_(\d+)_(\d+)\.txt$")

# CPU 사용률처럼 사람의 활동·하루 주기로 움직이는 신호 (실험 계획 5장 "CPU와 비슷한 UCR 파일")
# 원본만 사용 (DISTORTED·NOISE 변형 제외)
SIMILAR = ("PowerDemand", "Italianpowerdemand", "CIMIS44AirTemperature")


def list_files(subset="all"):
    """[(경로, 신호 이름, 학습구간끝)]. subset: all | similar"""
    out = []
    for p in sorted(UCR_DIR.glob("*.txt")):
        m = NAME_RE.match(p.name)
        if m is None:
            continue
        name, train_end = m.group(2), int(m.group(3))
        if subset == "similar" and re.sub(r"\d+$", "", name) not in SIMILAR:
            continue
        out.append((p, name, train_end))
    if not out:
        raise FileNotFoundError(f"no UCR files for subset '{subset}' in {UCR_DIR}. run scripts/download_ucr.py")
    return out


def load_values(path):
    # 대부분 한 줄에 값 하나, 일부 파일은 한 줄에 공백으로 구분된 값 전체
    return np.array(path.read_text().split(), dtype=np.float64)


def pretrain_windows(subset, W, h, max_windows, val_frac, seed):
    """각 파일의 학습 구간을 자기 통계로 정규화하고 윈도우를 만든다.

    - 학습 구간 앞쪽 (1 − val_frac)은 train, 뒤쪽 val_frac은 val (시간순)
    - 파일마다 윈도우는 최대 max_windows개 (긴 파일이 전체를 차지하지 않도록 무작위 추출)
    반환: (X_train, y_train), (X_val, y_val), 파일 수
    """
    rng = np.random.default_rng(seed)
    parts = {"train": ([], []), "val": ([], [])}
    files = list_files(subset)
    for path, _, train_end in files:
        v = load_values(path)[:train_end]
        z = (v - v.mean()) / (v.std() + 1e-8)
        cut = int(len(z) * (1 - val_frac))
        for split, (s, e) in {"train": (0, cut), "val": (cut, len(z))}.items():
            X, y, _ = make_windows(z, s, e, W, h)
            limit = max_windows if split == "train" else max(1, int(max_windows * val_frac))
            if len(X) > limit:
                idx = np.sort(rng.choice(len(X), limit, replace=False))
                X, y = X[idx], y[idx]
            parts[split][0].append(X)
            parts[split][1].append(y)
    join = lambda k: (np.concatenate(parts[k][0]), np.concatenate(parts[k][1]))
    return join("train"), join("val"), len(files)
