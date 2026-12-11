"""모든 모델이 따르는 공통 규칙.

- 입력: 윈도우 x, shape (N, W, 1)   (W = config의 data.window)
- 출력: kind에 따라 다름
    - "forecast"(예측 기반): 다음 h개 값, shape (N, h)
    - "reconstruct"(복원 기반, Step 4 이후 LSTM-AE): 복원한 윈도우, shape (N, W, 1)
- trainable: 학습이 필요한 모델이면 True. False면 train.py를 거치지 않고 바로 평가한다.

새 모델은 이 클래스를 상속하고 net(x)만 구현하면 된다.
revin=True면 forward()가 net() 앞뒤로 RevIN 정규화·역정규화를 붙인다 (src/models/revin.py).
"""
import torch
from torch import nn

from src.models.revin import RevIN


class BaseModel(nn.Module):
    kind = "forecast"     # "forecast" | "reconstruct"
    trainable = True

    def __init__(self, window, horizon, revin=False, **kwargs):
        super().__init__()
        self.window = window
        self.horizon = horizon
        self.revin = RevIN(1) if revin else None

    def net(self, x):
        raise NotImplementedError

    def forward(self, x):
        if self.revin is None:
            return self.net(x)
        return self.revin.denorm(self.net(self.revin.norm(x)))

    @torch.no_grad()
    def predict(self, X, batch_size=4096):
        """numpy (N, W, 1) → numpy 출력. 평가용 (그래디언트 없음, eval 모드)."""
        self.eval()
        X = torch.as_tensor(X, dtype=torch.float32)
        out = [self(X[i:i + batch_size]) for i in range(0, len(X), batch_size)]
        return torch.cat(out).numpy()
