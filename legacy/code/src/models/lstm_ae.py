"""Main model 2: LSTM Autoencoder (복원 기반). Malhotra et al., "LSTM-based Encoder-Decoder for
Multi-sensor Anomaly Detection", ICML Anomaly Detection Workshop 2016 (EncDec-AD)의 아이디어를 따름.

- 인코더 LSTM이 윈도우 W개를 읽고, 마지막 은닉 상태를 짧은 벡터(latent, 크기 config의 model.latent)로 압축
- 디코더 LSTM이 latent를 W번 반복해 입력받아 윈도우 전체를 복원
- 정상 윈도우만으로 학습하므로, 처음 보는 모양(이상)은 잘 복원하지 못함 → 복원 오차가 이상 점수

원 논문과 다른 점 (우리 설계): 원 논문의 디코더는 학습 때 실제 값, 추론 때 자기 예측값을 입력으로 받아
역순으로 복원한다. 여기서는 latent를 매 시점 똑같이 넣는 방식(학습·추론 동작이 같음)을 쓰고,
이상 점수도 원 논문의 마할라노비스 거리 대신 다른 모델과 같은 평균 절대 오차를 쓴다 (src/detect.py).
"""
from torch import nn

from src.models.base import BaseModel


class LSTMAutoencoder(BaseModel):
    kind = "reconstruct"
    trainable = True

    def __init__(self, window, horizon, hidden=64, layers=2, dropout=0.2, latent=16, **kwargs):
        super().__init__(window, horizon, **kwargs)
        drop = dropout if layers > 1 else 0.0
        self.encoder = nn.LSTM(1, hidden, num_layers=layers, batch_first=True, dropout=drop)
        self.to_latent = nn.Linear(hidden, latent)
        self.decoder = nn.LSTM(latent, hidden, num_layers=layers, batch_first=True, dropout=drop)
        self.head = nn.Linear(hidden, 1)

    def net(self, x):              # (N, W, 1) → (N, W, 1)
        _, (h, _) = self.encoder(x)
        z = self.to_latent(h[-1])                          # (N, latent)
        z = z.unsqueeze(1).expand(-1, x.size(1), -1)       # (N, W, latent)
        out, _ = self.decoder(z)
        return self.head(out)
