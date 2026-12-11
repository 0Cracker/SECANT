"""학습 코드 점검: 작은 배치 하나를 외울 수 있는지 (overfit sanity check).

    python scripts/check_train.py

윈도우 64개만으로 dropout 없이 오래 학습하면 손실이 거의 0까지 떨어져야 한다.
떨어지지 않으면 모델·손실·옵티마이저 연결에 버그가 있다는 뜻 (Karpathy, "A Recipe for Training Neural Networks", 2019).
학습률·gradient clipping은 실제 학습과 같은 값(config의 train)을 쓴다.
참고: clipping 없이 lr=3e-3이면 vanilla RNN은 손실이 0.107에서 멈춤 (기울기 폭발) → clipping 1.0이면 ~0.
"""
import torch
from torch import nn

from src.data import load_dataset
from src.models import build_model
from src.utils import load_config, set_seed

N = 64
# (step 수, 통과 기준: 마지막 손실 < 기준 × 첫 손실)
# LSTM-AE는 디코더가 같은 latent만 반복해서 받아 윈도우 전체를 만들어야 해서 수렴이 느림.
# 측정: 1,500 step 0.114 → 0.062, 5,000 step → 0.011 (latent = W로 병목을 없애도 비슷) → 버그가 아니라 느린 수렴
SETTINGS = {"mlp": (1500, 0.05), "rnn": (1500, 0.05), "lstm": (1500, 0.05), "lstm_ae": (5000, 0.15)}


def main():
    cfg = load_config("configs/default.yaml")
    d = cfg["data"]
    f = next(iter(load_dataset(cfg).values()))
    X = torch.as_tensor(f["train"][0][:N])
    y = torch.as_tensor(f["train"][1][:N])
    print(f"file {f['name']}  batch {tuple(X.shape)}")

    ok = True
    for name, (steps, ratio) in SETTINGS.items():
        set_seed(cfg["seed"])
        model = build_model(name, window=d["window"], horizon=d["horizon"],
                            **{**cfg["model"], "dropout": 0.0})
        opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
        loss_fn = nn.MSELoss()
        model.train()
        first = None
        for _ in range(steps):
            opt.zero_grad()
            loss = loss_fn(model(X), y if model.kind == "forecast" else X)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            opt.step()
            first = loss.item() if first is None else first
        last = loss.item()
        passed = last < ratio * first
        ok &= passed
        print(f"{name:<5} loss {first:.4f} → {last:.5f}  {'OK' if passed else 'FAIL'}")
    assert ok, "a model could not overfit a single small batch"
    print("all checks passed")


if __name__ == "__main__":
    main()
