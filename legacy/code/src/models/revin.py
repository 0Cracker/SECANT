"""RevIN: Reversible Instance Normalization — Kim et al., "Reversible Instance Normalization for
Accurate Time-Series Forecasting against Distribution Shift", ICLR 2022 (공식 구현 ts-kim/RevIN 을 따름).

입력 윈도우마다 자기 평균·표준편차로 정규화한 뒤(+ 학습 가능한 affine γ, β) 모델에 넣고,
모델 출력에 같은 통계를 거꾸로 적용해 원래 크기로 되돌린다.
→ 모델은 값의 "모양"만 학습하고, 학습 때 보지 못한 수준(level)으로 이동한 구간도 따라갈 수 있다.
"""
import torch
from torch import nn


class RevIN(nn.Module):
    def __init__(self, num_features=1, eps=1e-5, affine=True):
        super().__init__()
        self.eps, self.affine = eps, affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(num_features))
            self.beta = nn.Parameter(torch.zeros(num_features))

    def norm(self, x):                                  # x: (N, W, C)
        self.mean = x.mean(dim=1, keepdim=True).detach()          # (N, 1, C)
        self.std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        x = (x - self.mean) / self.std
        return x * self.gamma + self.beta if self.affine else x

    def denorm(self, y):                                # y: (N, h) 또는 (N, W, C)
        mean, std = (self.mean, self.std) if y.dim() == 3 else (self.mean[:, :, 0], self.std[:, :, 0])
        if self.affine:
            y = (y - self.beta) / (self.gamma + self.eps * self.eps)
        return y * std + mean
