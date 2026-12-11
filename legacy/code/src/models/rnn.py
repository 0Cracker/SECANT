"""Baseline: Vanilla RNN. h_t = tanh(W x_t + U h_{t-1} + b) (강의 슬라이드 40).

마지막 시점의 은닉 상태로 다음 h개 값을 예측. 기울기 소실 문제가 있어 LSTM과 비교 대상.
"""
from torch import nn

from src.models.base import BaseModel


class VanillaRNN(BaseModel):
    kind = "forecast"
    trainable = True

    def __init__(self, window, horizon, hidden=64, layers=2, dropout=0.2, **kwargs):
        super().__init__(window, horizon, **kwargs)
        self.rnn = nn.RNN(1, hidden, num_layers=layers, nonlinearity="tanh", batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, horizon)

    def net(self, x):              # (N, W, 1) → (N, h)
        out, _ = self.rnn(x)
        return self.head(out[:, -1])
