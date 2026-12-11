#!/bin/sh
# 실험 재현용: 컨테이너 안에서 실행
#   docker compose run --rm secant sh scripts/run_experiments.sh seeds
#   docker compose run --rm secant sh scripts/run_experiments.sh window
#   docker compose run --rm secant sh scripts/run_experiments.sh smoothing   (학습한 기본 모델 필요, 평가만)
#   docker compose run --rm secant sh scripts/run_experiments.sh pretrain all|similar   (UCR 사전학습 → NAB 추가 학습)
#   docker compose run --rm secant sh scripts/run_experiments.sh ablation  (latent, h, clipping, dropout, early stopping)
#   docker compose run --rm secant sh scripts/run_experiments.sh ablation_seeds  (ablation 중 차이가 컸던 설정의 seed 반복)
#   docker compose run --rm secant sh scripts/run_experiments.sh ensemble  (LSTM + LSTM-AE 점수 앙상블, seeds 실행 후, 평가만)
#   docker compose run --rm secant sh scripts/run_experiments.sh delay     (탐지 지연 열을 넣어 주요 결과 재평가, 평가만)
# 결과: results/metrics/<run>.csv → python scripts/summarize_runs.py 로 요약
set -e
MODELS="mlp rnn lstm lstm_ae"

case "$1" in
  seeds)    # 같은 설정, 초기화·셔플 seed만 바꿈 (기본 seed 42는 이미 실행된 것으로 가정)
    for s in 1 2 3 4; do
      for m in $MODELS; do
        python -m src.train --model "$m" --seed "$s"
        python -m src.evaluate --model "$m" --seed "$s" > /dev/null
      done
    done ;;
  window)   # 윈도우 길이 W (기본 48 = 4시간). 24 = 2시간, 96 = 8시간, 192 = 16시간
    for w in 24 96 192; do
      for m in $MODELS; do
        python -m src.train --model "$m" --set data.window=$w --tag "w$w"
        python -m src.evaluate --model "$m" --set data.window=$w --tag "w$w" > /dev/null
      done
    done ;;
  smoothing)  # 이상 점수 평활 (span = W = 48). 학습 없이 평가만 다시 함
    for sm in ewma mean; do
      for m in persistence moving_average $MODELS; do
        python -m src.evaluate --model "$m" --set detect.smooth.method=$sm --eval-tag "$sm" > /dev/null
      done
      for m in lstm lstm_ae; do
        python -m src.evaluate --model "$m" --untrained --set detect.smooth.method=$sm --eval-tag "$sm" > /dev/null
      done
    done
    for s in 1 2 3 4; do          # seed 반복도 EWMA로 평가 (seeds 실행 후)
      for m in $MODELS; do
        python -m src.evaluate --model "$m" --seed "$s" --set detect.smooth.method=ewma --eval-tag ewma > /dev/null
      done
    done ;;
  pretrain)   # $2 = all | similar. 사전학습이 없으면 먼저 실행. LSTM만 (LSTM-AE 제외, 실험 계획 5장)
    sub="$2"; ckpt="results/checkpoints/pretrain/lstm_$sub.pt"
    [ -f "$ckpt" ] || python -m src.pretrain --model lstm --subset "$sub"
    ev() {  # 평가: 평활 없음 + EWMA
      python -m src.evaluate --model lstm "$@" > /dev/null
      python -m src.evaluate --model lstm "$@" --set detect.smooth.method=ewma --eval-tag ewma > /dev/null
    }
    # 추가 학습 없이 그대로 (zero-shot). 무작위성이 없어 seed 하나
    python -m src.train --model lstm --init "$ckpt" --set train.max_epochs=0 --tag "zs_$sub"
    ev --tag "zs_$sub"
    for s in 42 1 2 3 4; do
      python -m src.train --model lstm --seed $s --init "$ckpt" --tag "pt_$sub"
      ev --seed $s --tag "pt_$sub"
      python -m src.train --model lstm --seed $s --init "$ckpt" --set train.lr=0.0001 --tag "pt_${sub}_lr1e-4"
      ev --seed $s --tag "pt_${sub}_lr1e-4"
    done ;;
  ablation)   # 설정 하나씩 바꿔 학습 (seed 42). 평가는 평활 없음 + EWMA
    one() {  # $1 = 모델, $2 = tag, 나머지 = --set 값
      m="$1"; tag="$2"; shift 2
      python -m src.train --model "$m" --set "$@" --tag "$tag"
      python -m src.evaluate --model "$m" --set "$@" --tag "$tag" > /dev/null
      python -m src.evaluate --model "$m" --set "$@" detect.smooth.method=ewma --tag "$tag" --eval-tag ewma > /dev/null
    }
    one lstm_ae latent8 model.latent=8
    one lstm_ae latent32 model.latent=32
    one lstm h3 data.horizon=3
    one lstm h6 data.horizon=6
    one lstm noclip train.grad_clip=0
    one lstm nodrop model.dropout=0.0
    one lstm noes train.patience=100 train.restore_best=false   # early stopping 없음: 100 epoch 학습, 마지막 가중치 사용
    ;;
  ablation_seeds)   # seed 42 ablation에서 차이가 컸던 h 3/6, dropout 0을 seed 1~4로 반복
    for s in 1 2 3 4; do
      for spec in "h3 data.horizon=3" "h6 data.horizon=6" "nodrop model.dropout=0.0"; do
        set -- $spec; tag="$1"; kv="$2"
        python -m src.train --model lstm --seed $s --set "$kv" --tag "$tag"
        python -m src.evaluate --model lstm --seed $s --set "$kv" --tag "$tag" > /dev/null
        python -m src.evaluate --model lstm --seed $s --set "$kv" detect.smooth.method=ewma --tag "$tag" --eval-tag ewma > /dev/null
      done
    done ;;
  ensemble)   # 같은 seed의 LSTM과 LSTM-AE 점수를 정규화해 평균
    for s in 42 1 2 3 4; do
      python -m src.ensemble --members lstm lstm_ae --seed $s > /dev/null
      python -m src.ensemble --members lstm lstm_ae --seed $s --set detect.smooth.method=ewma --eval-tag ewma > /dev/null
    done ;;
  delay)   # 탐지 지연(delay_median_min) 추가 후 주요 결과 다시 평가. 다른 지표는 그대로
    for s in 42 1 2 3 4; do
      if [ "$s" = 42 ]; then ms="persistence moving_average mlp rnn lstm lstm_ae"; else ms="lstm lstm_ae"; fi
      for m in $ms; do
        python -m src.evaluate --model $m --seed $s > /dev/null
        python -m src.evaluate --model $m --seed $s --set detect.smooth.method=ewma --eval-tag ewma > /dev/null
      done
      python -m src.ensemble --members lstm lstm_ae --seed $s > /dev/null
      python -m src.ensemble --members lstm lstm_ae --seed $s --set detect.smooth.method=ewma --eval-tag ewma > /dev/null
    done ;;
  *) echo "usage: $0 seeds|window|smoothing|pretrain|ablation|ablation_seeds|ensemble|delay"; exit 1 ;;
esac
