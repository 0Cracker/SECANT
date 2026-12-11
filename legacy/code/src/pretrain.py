"""UCR 사전학습 (실험 계획 5장 2번): UCR 정상 구간으로 모델 하나를 학습한 뒤, NAB 파일별로 추가 학습한다.

    python -m src.pretrain --model lstm --subset all       # UCR 250개 파일
    python -m src.pretrain --model lstm --subset similar   # CPU와 비슷한 13개 (전력 수요, 기온)

그 다음 추가 학습(fine-tuning)과 평가:
    python -m src.train --model lstm --init results/checkpoints/pretrain/lstm_all.pt --tag pt_all
    python -m src.evaluate --model lstm --tag pt_all

설정: configs/default.yaml 의 pretrain (모델 크기는 model, 최적화 설정은 train과 같은 형식)
"""
import argparse

import torch

from src.models import build_model
from src.train import CKPT_DIR, FIGURES_DIR, LOG_DIR, fit
from src.ucr import pretrain_windows
from src.utils import load_config, set_seed
from src.visualize import plot_losses


def run(model_name, cfg, subset, seed):
    d, p = cfg["data"], cfg["pretrain"]
    set_seed(seed)
    train, val, n_files = pretrain_windows(subset, d["window"], d["horizon"],
                                           p["max_windows_per_file"], p["val_frac"], seed)
    print(f"UCR {subset}: {n_files} files, train {len(train[0]):,} / val {len(val[0]):,} windows", flush=True)

    model = build_model(model_name, window=d["window"], horizon=d["horizon"], **cfg["model"])
    t = {**cfg["train"], **p["train"]}
    model, hist = fit(model, train, val, t, seed)

    name = f"{model_name}_{subset}"
    (CKPT_DIR / "pretrain").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CKPT_DIR / "pretrain" / f"{name}.pt")
    (LOG_DIR / "pretrain").mkdir(parents=True, exist_ok=True)
    hist.to_csv(LOG_DIR / "pretrain" / f"{name}.csv", index=False, float_format="%.6f")
    (FIGURES_DIR / "pretrain").mkdir(parents=True, exist_ok=True)
    plot_losses(hist, title=f"pretrain | {name}", path=FIGURES_DIR / "pretrain" / f"loss_{name}.png")
    print(hist.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nsaved results/checkpoints/pretrain/{name}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--subset", default="all", choices=["all", "similar"])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    run(args.model, cfg, args.subset, cfg["seed"])
