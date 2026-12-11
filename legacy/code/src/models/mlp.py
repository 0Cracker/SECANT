"""Baseline: Window MLP. 윈도우 W개를 한 줄로 펼쳐(flatten) 완전연결층으로 다음 값을 예측.

강의 슬라이드 11-22: 고정 길이 문맥만 보고, 시간 순서를 구조적으로 다루지 않는 모델.
"""
from torch import nn

from src.models.base import BaseModel


class WindowMLP(BaseModel):
    kind = "forecast"
    trainable = True

    def __init__(self, window, horizon, hidden=64, layers=2, dropout=0.2, **kwargs):
        super().__init__(window, horizon, **kwargs)
        blocks, d_in = [], window
        for _ in range(layers):
            blocks += [nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d_in = hidden
        self.mlp = nn.Sequential(nn.Flatten(), *blocks, nn.Linear(d_in, horizon))

    def net(self, x):              # (N, W, 1) → (N, h)
        return self.mlp(x)
