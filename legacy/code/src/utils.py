"""공통 유틸: 시드 고정, config 로드, 경로 관리, 구간 찾기."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path, overrides=()):
    """YAML config를 읽고, "섹션.키=값" 형태의 덮어쓰기를 적용한다 (ablation용).
    예: load_config("configs/default.yaml", ["model.revin=false", "data.window=96"])
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        node = cfg
        for k in parents:
            node = node[k]
        if last not in node:
            raise KeyError(f"unknown config key '{key}'")
        node[last] = yaml.safe_load(value)
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def segments(mask):
    """bool 배열에서 연속으로 True인 구간 목록 [(시작, 끝+1), ...]. 이상 구간·판정 덩어리 찾기에 사용."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2], edges[1::2]))
