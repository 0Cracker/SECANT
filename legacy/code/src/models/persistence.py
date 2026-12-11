"""Baseline: Persistence (naive). 다음 값 = 마지막 관측값 (ŷ_{t..t+h-1} = x_{t-1}). 학습 없음."""
from src.models.base import BaseModel


class Persistence(BaseModel):
    kind = "forecast"
    trainable = False

    def net(self, x):                           # (N, W, 1)
        return x[:, -1, :].expand(-1, self.horizon)   # (N, h)
