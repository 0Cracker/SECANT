# SECANT

**SE**rver **C**pu **A**nalysis and a**N**omaly de**T**ection
LSTM-based Forecasting and Anomaly Detection for Server CPU Utilization

> 할선(secant line)은 곡선 위의 두 점을 잇는 직선입니다.
> 과거의 관측 점들로 곡선이 다음에 어디로 갈지 가늠하듯, SECANT는 과거 CPU 사용률로 다음 값을 예측합니다.

## 개요

서버 CPU 사용률이 **다음에 어떻게 될지 LSTM으로 예측**하고, 예측이 크게 빗나가는 순간을 **이상(장애)** 으로 탐지합니다.

```
과거 W개 관측 ──▶ LSTM ──▶ 예측값 ŷ
                              │
          실제값 y ────────────┤
                              ▼
               오차 |y − ŷ| > 임계값 ?  ──▶ 이상 탐지
```

- **데이터**: [NAB (Numenta Anomaly Benchmark)](https://github.com/numenta/NAB): AWS EC2 서버 CPU 사용률 등 실제 시계열과, 이상 구간 정답 라벨
- **모델**: LSTM (main) vs. Persistence / Moving Average / Window MLP / Vanilla RNN (baselines)
- **평가**: 예측 성능(MAE, RMSE)과 이상 구간 단위 탐지 성능(Precision, Recall, F1)

자세한 구조, 모델, 설계 결정은 [INFORMATION.md](INFORMATION.md)를 참고하세요.

## 실행 방법

[Docker](https://docs.docker.com/get-docker/)와 Docker Compose만 있으면 됩니다. Python·PyTorch 등은 컨테이너 안에 설치됩니다.

### 1. 환경 구축 (최초 1회)

```bash
git clone https://github.com/TranserZ/secant.git
cd secant
docker compose build
docker compose run --rm secant python scripts/check_env.py   # 버전 출력 + "LSTM forward OK" 확인
```

### 2. 데이터 다운로드

```bash
docker compose run --rm secant python scripts/download_nab.py   # data/raw/ 에 CPU 사용률 CSV 11개와 라벨 저장
```

데이터 탐색 결과는 `notebooks/01_eda.ipynb`에 있습니다.

### 3. 이상 탐지 및 평가 (학습 없는 모델)

```bash
docker compose run --rm secant python -m src.evaluate --model persistence
docker compose run --rm secant python -m src.evaluate --model moving_average
```

- 숫자: `results/metrics/<model>.csv` (파일별 점수 + `TOTAL` 행)
- 그림: `results/figures/<model>/<파일>.png` (test 구간의 실제값·예측값, 이상 점수·임계값, 이상 구간)
- 임계값·평활 설정은 `configs/default.yaml`의 `detect`

### 4. 학습 모델 (MLP, RNN, LSTM, LSTM-AE)

```bash
docker compose run --rm secant python scripts/check_train.py            # 학습 코드 점검 (작은 배치를 외우는지)
docker compose run --rm secant python -m src.train --model lstm         # 파일 8개 각각 학습 (mlp, rnn, lstm, lstm_ae)
docker compose run --rm secant python -m src.evaluate --model lstm      # 학습한 모델 평가
docker compose run --rm secant python -m src.evaluate --model lstm --untrained   # 학습하지 않은 같은 모델 (기준선)
```

- 가중치: `results/checkpoints/<model>/<파일>.pt` (git에 올리지 않음. 각자 학습해서 생성)
- 손실 기록·곡선: `results/metrics/train_logs/<model>/`, `results/figures/<model>/loss_<파일>.png`
- 모델 크기·학습 설정은 `configs/default.yaml`의 `model`, `train`. `--seed N`으로 다른 seed 실행 (결과 이름에 `_seedN`)

반복 실험 (seed 5개, 윈도우 길이 W ablation)과 요약:

```bash
docker compose run --rm secant sh scripts/run_experiments.sh seeds     # seed 1~4 추가 학습·평가
docker compose run --rm secant sh scripts/run_experiments.sh window    # W = 24, 96, 192
docker compose run --rm secant sh scripts/run_experiments.sh smoothing # 이상 점수 평활 (EWMA / 윈도우 평균), 평가만
docker compose run --rm secant sh scripts/run_experiments.sh ablation  # latent, h, clipping, dropout, early stopping
docker compose run --rm secant sh scripts/run_experiments.sh ablation_seeds  # h 3/6, dropout 0 seed 반복
docker compose run --rm secant sh scripts/run_experiments.sh ensemble  # LSTM + LSTM-AE 점수 앙상블 (seeds 실행 후)
docker compose run --rm secant sh scripts/run_experiments.sh delay     # 탐지 지연을 넣어 주요 결과 재평가
docker compose run --rm secant python scripts/summarize_runs.py seeds  # → results/metrics/summary_seeds.csv
docker compose run --rm secant python scripts/summarize_runs.py window
docker compose run --rm secant python scripts/summarize_runs.py smoothing
docker compose run --rm secant python scripts/summarize_runs.py ablation
docker compose run --rm secant python scripts/summarize_runs.py extra   # ablation seed 반복 + 앙상블
docker compose run --rm secant python scripts/summarize_runs.py delay   # 탐지 지연
```

UCR 사전학습 → NAB 추가 학습 (LSTM):

```bash
docker compose run --rm secant python scripts/download_ucr.py                # UCR anomaly archive (184MB)
docker compose run --rm secant sh scripts/run_experiments.sh pretrain all    # 사전학습(약 50분) + 추가 학습 seed 5개
docker compose run --rm secant sh scripts/run_experiments.sh pretrain similar
docker compose run --rm secant python scripts/summarize_runs.py pretrain
```

### 5. 시각화 (Jupyter)

```bash
docker compose up jupyter     # 브라우저에서 http://localhost:8888 접속, 종료는 Ctrl+C
```

### (선택) VS Code Dev Container

VS Code + Dev Containers 확장 설치 후, 명령 팔레트에서 **Dev Containers: Reopen in Container**를 실행하면 컨테이너 안에서 바로 개발할 수 있습니다.

### (대안) Docker 없이 로컬 실행

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

협업 규칙은 [CONTRIBUTING.md](CONTRIBUTING.md)를 참고하세요.

## 팀 / 과목

- SWE-3052 Introduction to Deep Neural Networks, Fall 2026, SKKU
