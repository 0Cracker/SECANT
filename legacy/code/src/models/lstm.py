"""Main model 1: LSTM forecaster (강의 슬라이드 65-66).

게이트 f, i, o와 cell state c_t = f⊙c_{t-1} + i⊙c̃_t 로 긴 의존성을 학습.
마지막 시점의 은닉 상태 h_t로 다음 h개 값을 예측 (many-to-one).
"""
from torch import nn

from src.models.base import BaseModel


class LSTMForecaster(BaseModel):
    kind = "forecast"
    trainable = True

    def __init__(self, window, horizon, hidden=64, layers=2, dropout=0.2, **kwargs):
        super().__init__(window, horizon, **kwargs)
        self.lstm = nn.LSTM(1, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, horizon)

    def net(self, x):              # (N, W, 1) → (N, h)
        out, _ = self.lstm(x)
        return self.head(out[:, -1])
