"""Baseline: Moving Average. 다음 값 = 윈도우 전체 평균. 학습 없음."""
from src.models.base import BaseModel


class MovingAverage(BaseModel):
    kind = "forecast"
    trainable = False

    def net(self, x):                           # (N, W, 1)
        return x.mean(dim=1).expand(-1, self.horizon)  # (N, h)
