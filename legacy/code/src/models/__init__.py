"""모델 레지스트리: 이름(config·명령줄의 --model) → 모델 클래스.

새 모델을 추가하면 아래 MODELS에 한 줄 등록한다.
"""
from src.models.lstm import LSTMForecaster
from src.models.lstm_ae import LSTMAutoencoder
from src.models.mlp import WindowMLP
from src.models.moving_average import MovingAverage
from src.models.persistence import Persistence
from src.models.rnn import VanillaRNN

MODELS = {
    "persistence": Persistence,
    "moving_average": MovingAverage,
    "mlp": WindowMLP,
    "rnn": VanillaRNN,
    "lstm": LSTMForecaster,
    "lstm_ae": LSTMAutoencoder,
}


def build_model(name, window, horizon, **kwargs):
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}'. choose from: {', '.join(MODELS)}")
    return MODELS[name](window=window, horizon=horizon, **kwargs)
