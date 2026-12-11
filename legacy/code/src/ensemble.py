"""앙상블 (실험 계획 5장 4번, 우리 설계): 여러 모델의 이상 점수를 정규화해 평균한 점수로 탐지한다.

    python -m src.ensemble --members lstm lstm_ae
    python -m src.ensemble --members lstm lstm_ae --set detect.smooth.method=ewma --eval-tag ewma
    python -m src.ensemble --members lstm lstm_ae --seed 1

파일마다
1. 각 모델의 val·test 이상 점수 (평활 설정이 있으면 모델별로 먼저 평활)
2. 모델별로 val 점수의 평균·표준편차로 정규화 (점수 크기가 모델마다 달라 그대로 더할 수 없음.
   val은 이상 구간을 뺀 정상 시점이므로 test 정보는 쓰지 않음)
3. 정규화한 점수의 평균 → 이후 임계값·채점은 다른 모델과 같음 (src/evaluate.py)

결과: results/metrics/ens_<모델1>+<모델2>[_seed<n>][_<eval-tag>].csv
"""
import argparse

import numpy as np

from src.detect import anomaly_score, smooth
from src.evaluate import evaluate_all, load_models
from src.utils import load_config


class EnsembleScorer:
    kind = "ensemble"

    def __init__(self, models):
        self.models = models

    def scores(self, f, cfg):
        (Xv, yv, _), (Xt, yt, _) = f["val"], f["test"]
        zs_v, zs_t = [], []
        for m in self.models:
            sv = smooth(anomaly_score(m.kind, Xv, yv, m.predict(Xv)), cfg["detect"])
            st = smooth(anomaly_score(m.kind, Xt, yt, m.predict(Xt)), cfg["detect"])
            mu, sd = sv.mean(), sv.std() + 1e-12
            zs_v.append((sv - mu) / sd)
            zs_t.append((st - mu) / sd)
        return np.mean(zs_v, axis=0), np.mean(zs_t, axis=0)


def run(members, cfg, seed=None, eval_tag=""):
    seed = cfg["seed"] if seed is None else seed
    getters = [load_models(m, cfg, seed=seed) for m in members]
    run = "ens_" + "+".join(members)
    if seed != cfg["seed"]:
        run += f"_seed{seed}"
    if eval_tag:
        run += f"_{eval_tag}"
    return evaluate_all(lambda name: EnsembleScorer([g(name) for g in getters]), run, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--members", nargs="+", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    parser.add_argument("--eval-tag", default="")
    args = parser.parse_args()
    df, out = run(args.members, load_config(args.config, args.set), args.seed, args.eval_tag)
    print(df[df["file"] == "TOTAL"].to_string(index=False))
    print(f"\nsaved {out.name}")
