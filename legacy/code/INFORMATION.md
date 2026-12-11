# SECANT 상세 정보

README에 담기엔 깊지만 프로젝트를 이해하는 데 중요한 내용을 정리한 문서입니다.
구현이 진행되면 각 섹션을 갱신합니다.

---

## 1. 디렉토리 구조

```
secant/
├── README.md              프로젝트 개요 + 실행 방법
├── INFORMATION.md         (이 문서) 상세 정보
├── CONTRIBUTING.md        협업 규칙 (브랜치, PR, 커밋, 기록)
├── requirements.txt       파이썬 의존성 (버전 고정, torch는 Dockerfile에서 설치)
├── Dockerfile             실행 환경 이미지 (python 3.12.16-slim + torch 2.14.1 CPU)
├── docker-compose.yml     실행 서비스: secant(명령 실행), jupyter(localhost:8888)
├── .dockerignore          빌드 컨텍스트를 requirements.txt로 제한
├── .devcontainer/         VS Code Dev Container 설정
├── .gitignore
├── configs/
│   └── default.yaml       실험 설정 (W, h, hidden size, lr, 임계값 등)
├── data/
│   ├── raw/               NAB 원본 CSV + 라벨 JSON (수정 금지)
│   └── processed/         전처리된 중간 데이터
├── scripts/
│   ├── check_env.py       환경 점검 (패키지 버전 + LSTM 동작 확인)
│   ├── check_metrics.py   채점 지표 검증 (구간 단위 규칙, VUS 이식 정확성)
│   ├── check_train.py     학습 코드 점검 (작은 배치 하나를 외우는지)
│   ├── run_experiments.sh seed 반복, W ablation 실행
│   ├── summarize_runs.py  여러 실행 결과(TOTAL 행)를 표로 요약
│   ├── download_nab.py    NAB 데이터 다운로드
│   └── download_ucr.py    UCR anomaly archive 다운로드 (사전학습용, 184MB)
├── src/
│   ├── __init__.py
│   ├── data.py            로드 → 시간순 분할 → 정규화 → 슬라이딩 윈도우
│   ├── train.py           학습 루프 (파일별 학습, MSE, Adam, gradient clipping, early stopping, --init 추가 학습)
│   ├── ucr.py             UCR 정상 구간 → 사전학습 윈도우
│   ├── pretrain.py        UCR 사전학습 (모델 하나)
│   ├── ensemble.py        여러 모델의 이상 점수를 정규화해 평균 (앙상블)
│   ├── detect.py          이상 점수(예측 오차 또는 복원 오차) → 평활(EWMA) → 임계값 판정
│   ├── evaluate.py        MAE/RMSE + 이상 구간 단위 Precision/Recall/F1, 실행 진입점
│   ├── vus.py             VUS-PR/VUS-ROC (Paparrizos et al. 2022 저자 구현 이식)
│   ├── visualize.py       결과 그림 (test 구간 실제값·예측값 / 점수·임계값 / 이상 구간)
│   ├── utils.py           시드 고정, config 로드(+ 명령줄 덮어쓰기), 경로, 구간(segments) 찾기
│   └── models/            ★ 모델 하나당 파일 하나
│       ├── __init__.py    모델 레지스트리 (이름 → 클래스)
│       ├── base.py        공통 인터페이스 (+ RevIN 적용)
│       ├── revin.py       RevIN: 윈도우별 정규화 (Kim T. et al., ICLR 2022)
│       ├── persistence.py
│       ├── moving_average.py
│       ├── mlp.py
│       ├── rnn.py
│       ├── lstm.py
│       └── lstm_ae.py     LSTM Autoencoder (복원 기반)
├── notebooks/             EDA, 결과 시각화 (계산은 src/에서 import)
├── results/
│   ├── checkpoints/       학습된 가중치 (.pt, git에 올리지 않음)
│   ├── figures/           보고서·영상용 그래프
│   └── metrics/           모델·설정별 수치 결과 (CSV), train_logs/ (epoch별 손실)
└── history/               날짜별 작업 기록 (사용법: history/instruction.md)
```

### 데이터 흐름

```
scripts/download_nab.py → src/data.py → src/models/* + src/train.py → src/detect.py → src/evaluate.py
      (데이터 받기)        (윈도우 생성)        (예측·복원 모델 학습)        (이상 판정)       (채점)
```

---

## 2. 모델

모델은 이상을 찾는 방식에 따라 두 종류로 나뉩니다.

| 종류 | 입력 → 출력 | 이상 점수 | 아이디어 |
|---|---|---|---|
| 예측 기반 | 윈도우 `(batch, W, features)` → 다음 값 `(batch, h)` | 예측 오차 \|y − ŷ\| | 정상 패턴을 배운 모델이 다음 값을 크게 틀리면 이상 |
| 복원 기반 | 윈도우 `(batch, W, features)` → 복원된 윈도우 `(batch, W, features)` | 복원 오차 \|x − x̂\| (윈도우 평균) | 정상 윈도우만 복원하도록 배운 모델이 잘 복원하지 못하면 이상 |

두 종류 모두 `src/models/base.py`의 `BaseModel`을 상속합니다. 클래스 속성으로 종류를 표시합니다.

- `kind = "forecast"` 또는 `"reconstruct"`
- `trainable = True / False`. False면 `train.py`를 거치지 않고 바로 평가합니다.

생성자는 `Model(window, horizon, **kwargs)`, 평가 때는 `model.predict(X)`(numpy 입출력)를 씁니다.
각 모델은 `net(x)`만 구현하고, `forward()`는 `BaseModel`이 맡습니다. `revin=True`면 `net()` 앞뒤로
RevIN 정규화·역정규화를 붙입니다(아래 "RevIN" 참고).
`train.py`는 종류에 맞는 정답(다음 값 또는 입력 윈도우 자체)으로 손실을 계산하고,
`detect.py`는 모델 종류와 상관없이 **이상 점수**만 받아 판정합니다.

| 모델 | 파일 | 종류 | 학습 | 역할 | 상태 |
|---|---|---|---|---|---|
| Persistence | `persistence.py` | 예측 | ✗ | ŷ = x_t. 가장 단순한 기준선 | ✅ 완료 |
| Moving Average | `moving_average.py` | 예측 | ✗ | ŷ = 윈도우 평균 (W개 전체) | ✅ 완료 |
| Window MLP | `mlp.py` | 예측 | ✓ | 윈도우 평탄화 후 FC(ReLU). 고정 문맥의 한계 확인 | ✅ 완료 |
| Vanilla RNN | `rnn.py` | 예측 | ✓ | 은닉 상태 순환(tanh). 기울기 소실 비교 대상 | ✅ 완료 |
| **LSTM** | `lstm.py` | 예측 | ✓ | **메인 모델 1**. 게이트 + cell state | ✅ 완료 |
| **LSTM-AE** | `lstm_ae.py` | 복원 | ✓ | **메인 모델 2**. LSTM 인코더가 윈도우를 짧은 벡터(latent)로 압축하고 LSTM 디코더가 다시 복원. LSTM + Autoencoder 결합 | ✅ 완료 |

학습 모델(MLP, RNN, LSTM, LSTM-AE)은 공정한 비교를 위해 크기를 맞춥니다: hidden 64, 2층, dropout 0.2, RevIN 사용
(`configs/default.yaml`의 `model`). 예측 기반의 마지막 층은 모두 Linear(hidden → h)입니다.

### LSTM-AE (`src/models/lstm_ae.py`)

Malhotra et al. (2016) EncDec-AD의 아이디어를 따릅니다.

1. 인코더 LSTM(2층, hidden 64)이 윈도우 W개를 읽고, 마지막 은닉 상태를 Linear로 latent(16차원)로 압축
2. 디코더 LSTM(2층, hidden 64)이 latent를 W번 반복해서 입력받아 윈도우 전체를 복원
3. 이상 점수 = 복원 오차의 윈도우 평균 |x − x̂| (`detect.py`). 시점 t의 점수는 직전 W개 시점 [t−W, t)의 복원 오차

원 논문과 다른 점 (우리 설계):
- 원 논문의 디코더는 학습 때 실제 값, 추론 때 자기 예측값을 입력으로 받아 역순으로 복원합니다. 여기서는 latent를 매 시점 똑같이 넣어 학습·추론 동작을 같게 했습니다.
- 이상 점수는 원 논문의 마할라노비스 거리 대신 다른 모델과 같은 평균 절대 오차를 씁니다(같은 판정 규칙으로 비교하기 위해).

참고: 작은 배치 점검에서 LSTM-AE는 수렴이 느립니다 (1,500 step 0.114 → 0.062, 5,000 step → 0.011). latent = W로 병목을 없애도 비슷해서, 같은 latent만 반복해 받는 디코더 구조 때문으로 봅니다. 손실은 꾸준히 줄어 버그는 아닙니다.

### 학습 (`src/train.py`)

| 항목 | 설정 | 이유 |
|---|---|---|
| 학습 단위 | **파일마다 모델 하나** (8개) | Hundman et al. (2018)이 채널마다 모델을 따로 학습한 방식. 서버마다 정상 패턴이 다름 |
| 손실 / 최적화 | MSE / Adam (lr 0.001), batch 64 | |
| gradient clipping | norm 1.0 | 기울기 폭발 방지 (강의 슬라이드 58-59). 아래 점검에서 실제로 필요함을 확인 |
| early stopping | val 손실(이상 구간을 뺀 정상 윈도우)이 10 epoch 동안 나아지지 않으면 중단, 가장 좋았던 가중치로 복원 | overfitting 방지 |
| 재현성 | 파일마다 같은 seed로 초기화·셔플 | |

- **학습 코드 점검** (`scripts/check_train.py`): 윈도우 64개만으로 dropout 없이 1,500 step 학습하면 세 모델 모두 손실이 0까지 떨어짐을 확인 (Karpathy, 2019의 "작은 배치 하나를 외우는지" 점검).
  - 같은 점검에서 **clipping 없이 lr 3e-3이면 vanilla RNN의 손실이 0.107에서 멈추고, clipping 1.0이면 ~0으로 떨어짐**. 강의의 기울기 폭발 내용을 우리 데이터에서 확인한 사례
- 손실 곡선: `results/figures/<model>/loss_<파일>.png`. 8개 파일 모두 3분 안에 학습 (CPU)

### RevIN (`src/models/revin.py`)

Kim T. et al. (ICLR 2022)의 Reversible Instance Normalization. 공식 구현(ts-kim/RevIN)과 같은 계산입니다.

1. 입력 윈도우마다 자기 평균 μ, 표준편차 σ로 정규화하고 학습 가능한 γ, β를 적용: x̃ = γ·(x − μ)/σ + β
2. 모델이 x̃로 예측
3. 예측값을 거꾸로 되돌림: ŷ = (ŷ̃ − β)/γ · σ + μ

**도입 이유: test에서 값 수준이 학습 범위를 크게 벗어나는 파일이 있습니다** (z-score 기준 test 평균: cc0c53 +14.2, e47b3b +5.9, ac20cd +2.0, 5f5533 −1.5).
RNN과 LSTM은 은닉 상태가 tanh로 −1 ~ 1에 묶여 있어 예측값이 학습 때 본 범위를 벗어나지 못합니다.
RevIN 없이 학습한 LSTM은 cc0c53(실제 −2.7 ~ 54.4)에서 −1.3 ~ 0.6만 예측했고, 그 결과 test의 60%를 이상으로 판정했습니다.
RevIN을 쓰면 모델은 값의 크기가 아니라 모양만 학습합니다.

- 한계: 수준이 갑자기 바뀌는 순간은 큰 오차로 잡히지만, 바뀐 수준이 계속되는 구간은 "정상"으로 따라갑니다. 지속되는 수준 변화는 복원 기반(LSTM-AE)과 비교할 지점
- Persistence와 Moving Average는 평행이동·배율에 영향받지 않는 모델이라 RevIN을 붙여도 결과가 같아 적용하지 않음

### 새 모델 추가 방법

1. `src/models/<model_name>.py` 파일을 새로 만든다.
2. `BaseModel`을 상속해 `net(x)`를 구현하고, 종류(예측/복원)와 `trainable`을 지정한다. 생성자는 `**kwargs`를 `super().__init__`에 넘긴다(RevIN 옵션).
3. `src/models/__init__.py` 레지스트리에 등록한다.
4. `configs/`에서 `model.name: <model_name>`으로 선택한다.
5. 이 문서의 모델 표와 `history/`에 기록한다.

---

## 3. 데이터

- **출처**: NAB (Numenta Anomaly Benchmark), 커밋 `ea702d7` 고정. `scripts/download_nab.py`가 이름에 `cpu_utilization`이 들어간 CSV 11개를 받음
- **형식**: CSV (`timestamp`, `value`), 5분 간격, 빠진 시점 거의 없음 (최대 간격 20분)
- **라벨**: `data/raw/labels/combined_windows.json`: 파일별 이상 구간 `[시작, 끝]` 목록 (파일당 전체의 약 10%)
- **EDA**: `notebooks/01_eda.ipynb`, 그림 `results/figures/eda_overview.png`
- **사전학습용 추가 데이터 (실험 2)**: UCR anomaly archive (Wu & Keogh, 2021). 단변량 시계열 250개, zip 184MB. 서버 데이터는 없고 절반 이상이 심전도·호흡·혈압 같은 생체 신호. 실험 2 단계에서 다운로드

### 평가 기준: 분할 방식 (방법 A)

| 구분 | 범위 | 용도 |
|---|---|---|
| train | 앞 45% | 학습. 이상 구간은 마스킹(학습에서 제외) |
| val | 45 ~ 60% | early stopping, 임계값 계산. 이상 구간은 마스킹 |
| test | 마지막 40% | 채점. 라벨은 여기서만 채점에 사용 |

- **바꾼 이유**: 첫 안(60/20/20, train에 이상이 없는 파일만 사용)은 사용 파일 4개, test 이상 구간 5개뿐이었음. 1~2개만 더 맞히거나 틀려도 F1이 크게 흔들려 평가를 믿기 어려움 → 방법 A로 사용 파일 8개, test 이상 구간 10개로 늘림
- train·val 라벨은 이상 구간을 빼는 데만 쓰고, test 라벨은 채점에만 씀 → 정보 누수 없음
- 사용 파일 8개는 분할 경계에 걸치는 이상 구간이 없음

### 사용 파일 (8개, test 이상 구간 총 10개)

| 파일 | 길이 | train·val 이상 (마스킹) | test 이상 | test 이상 유형 |
|---|---|---|---|---|
| `realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv` | 4,032 | 0 | 2 | 스파이크 |
| `realAWSCloudwatch/ec2_cpu_utilization_53ea38.csv` | 4,032 | 1 | 1 | 변동 증가 |
| `realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv` | 4,032 | 1 | 1 | 스파이크 후 레벨 하락 |
| `realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv` | 4,032 | 0 | 1 | 레벨 상승 |
| `realAWSCloudwatch/ec2_cpu_utilization_fe7f93.csv` | 4,032 | 2 | 1 | 눈에 띄지 않음 |
| `realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv` | 4,032 | 0 | 2 | 레벨 상승, 작은 스파이크 |
| `realAWSCloudwatch/rds_cpu_utilization_e47b3b.csv` | 4,032 | 1 | 1 | 레벨 상승 |
| `realKnownCause/cpu_utilization_asg_misconfiguration.csv` | 18,050 | 0 | 1 | 급락 |

- 제외: `77c1ca`, `825cc2` (이상 구간이 train·val에만 있어 test에서 평가 불가)
- (선택) `ec2_cpu_utilization_c6585a.csv`: 이상이 없는 파일 → 오탐(false positive) 확인용
- 53ea38, fe7f93은 노이즈가 많아 탐지가 어려움 → 첫 안보다 점수가 낮을 수 있지만, 모든 모델을 같은 test set으로 비교하므로 문제없음

### 데이터 특징 (모델링에 영향)

- 값의 크기가 파일마다 크게 다름 (평균 0.09 ~ 89.8) → 파일별 정규화
- 정상인데 튀는 값이 많음 (24ae8d의 주기적 스파이크 등) → 오탐 원인, EWMA 평활로 완화 가능
- 라벨은 없지만 이상처럼 보이는 구간이 있음 (ac20cd 초반 급락) → train이 완벽히 정상은 아님 (한계)
- 레벨이 크게 바뀐 뒤 그대로 유지되는 파일이 있음 (cc0c53, e47b3b, ac20cd). 정규화 값이 train 범위를 크게 벗어남 (cc0c53은 test에서 최대 z = 54) → 바뀐 이후 구간 전체가 이상으로 잡힐 수 있음. 정적 vs 동적 임계값 ablation에서 확인

### 전처리 (`src/data.py`)

`load_dataset(cfg)`가 config의 파일마다 아래 결과를 돌려줍니다. 설정값(분할 비율, W, h, 파일 목록)은 `configs/default.yaml`의 `data`에 있습니다.

1. **분할**: 방법 A 비율로 train / val / test 경계 인덱스 계산
2. **정규화**: z-score. 평균·표준편차는 **train 구간의 정상 시점**에서만 계산
3. **윈도우**: 예측 시점 t마다 입력 = 앞의 W개 `(W, 1)`, 정답 = t부터 h개 `(h,)`
   - 윈도우는 예측 시점 t가 속한 split에 들어감 (입력은 앞 split에 걸칠 수 있음, 과거 데이터라 문제없음)
   - train·val: 입력이나 정답이 이상 구간에 걸치면 제외
   - test: 모든 시점 사용
4. **반환**: 파일별 dict. `train` / `val` / `test` = `(X, y, t)` (X: `(N, W, 1)`, y: `(N, h)`, t: 각 윈도우의 예측 시점 인덱스), `label` = 시점별 이상 여부 (채점용)

| 파일 | train | val | test | test 이상 시점 |
|---|---|---|---|---|
| ec2_24ae8d | 1,766 | 605 | 1,613 | 402 |
| ec2_53ea38 | 1,517 | 605 | 1,613 | 201 |
| ec2_5f5533 | 1,517 | 605 | 1,613 | 201 |
| ec2_ac20cd | 1,766 | 605 | 1,613 | 403 |
| ec2_fe7f93 | 1,583 | 422 | 1,613 | 135 |
| rds_cc0c53 | 1,766 | 605 | 1,613 | 402 |
| rds_e47b3b | 1,517 | 605 | 1,613 | 201 |
| asg_misconfiguration | 8,074 | 2,708 | 7,220 | 1,499 |

(윈도우 개수, W = 48, h = 1 기준. 확인: `python -m src.data`)

### 이상 판정 (`src/detect.py`)

설정은 `configs/default.yaml`의 `detect`에 있습니다. 파일마다 다음 순서로 판정합니다.

1. **이상 점수**
   - 예측 기반: |y − ŷ| (h > 1이면 h개 평균)
   - 복원 기반: |x − x̂| (윈도우 평균)
2. **(선택) 평활** (`detect.smooth.method`, 기본값 `none`). 둘 다 과거 값만 써서 미래 정보가 섞이지 않습니다. 효과는 ablation에서 비교합니다.
   - `ewma`: `s_t = α·score_t + (1−α)·s_{t−1}`, α = 2/(span+1). Hundman et al. (2018)이 예측 오차를 평활한 방식 (telemanom `ewm(span=...)`)
   - `mean`: 직전 span개 점수의 평균. LSTM-AE 점수(윈도우 W개의 오차 평균)와 같은 모양을 예측 오차에 주는 대조군 (우리 설계)
   - span = 48 (= W)
   - 참고: val은 이상 구간을 뺀 상태라 시점이 이어지지 않습니다. 평활을 켜면 끊긴 곳 앞뒤가 섞이는 근사가 생깁니다.
3. **임계값**: val 점수(정상 시점만)의 **99번째 백분위수**(`threshold: percentile`, `q: 99`). 대안은 `mean_std`(평균 + k·표준편차)입니다.
   - 백분위수를 고른 이유: 오차 분포가 한쪽으로 길게 치우쳐 있어 평균 + 3σ는 잘 맞지 않습니다.
4. **판정**: test 점수 > 임계값이면 "이상"

### 채점 (`src/evaluate.py`)

지표마다 근거 문헌을 따릅니다. 문헌 그대로가 아니라 우리가 정한 부분은 **(우리 설계)**로 표시했습니다.
검증 스크립트: `docker compose run --rm secant python scripts/check_metrics.py`

#### ① 이상 구간 단위 Precision / Recall / F1: Hundman et al. (2018) §4.1, telemanom 구현

| 항목 | 규칙 |
|---|---|
| 판정 구간 확장 | "이상" 판정 시점마다 앞뒤 `error_buffer`개를 붙인 뒤, 연속된 시점을 하나의 판정 구간으로 묶음. 가까운 판정들이 한 경보로 합쳐짐 (telemanom `error_buffer`, 원 구현 기본값 100) |
| TP | 이상 구간(라벨 연속 덩어리)과 겹치는 판정 구간이 하나라도 있으면 그 이상 구간 1개. 여러 판정 구간이 겹쳐도 1개 |
| FN | 겹치는 판정 구간이 없는 이상 구간 |
| FP | 어떤 이상 구간과도 겹치지 않는 판정 구간 하나당 1개 |
| P / R / F1 | TP/(TP+FP), TP/(TP+FN), 조화평균. 분모가 0이면 0 |

- **`error_buffer = 6` (우리 설계):** 5분 × 6 = 앞뒤 30분이라, 1시간 안에 나온 판정은 한 경보로 묶입니다. telemanom의 100은 다른 샘플링 간격의 데이터 기준이라 그대로 쓸 수 없습니다. 값에 따른 변화는 ablation에서 확인합니다.
- 원 구현과 다른 점: telemanom은 길이 1짜리 판정 구간을 버리지만, buffer > 0이면 길이 1인 구간이 생기지 않으므로 차이가 없습니다.

#### ② 무작위 판정 점검 (`f1_random`): 보조 지표, (우리 설계)

- 파일마다 모델과 같은 비율(`flag_rate`)로 무작위 판정하고 ①과 같은 규칙으로 채점, 200회 평균입니다.
- **목적:** 넓은 이상 구간에서는 "구간 안에 한 점만 맞혀도 인정"하는 규칙이 우연히도 쉽게 높아집니다. Kim et al. (2022) §3.2가 보인 이 현상을 우리 데이터에서 확인하는 용도입니다.
- **문헌이 권하는 기준선**은 학습하지 않은(무작위 초기화) 모델입니다 (Kim et al. §4.1: 새 모델이 이 기준선을 넘지 못하면 효과를 다시 검토해야 함). Step 4에서 추가합니다.

#### ③ VUS-PR / VUS-ROC (주 지표): Paparrizos et al. (2022), `src/vus.py`

- **왜:** 임계값 기반 지표(①)는 임계값·노이즈·이상 비율에 크게 흔들리고(§3.1), 시점 단위 AUC는 구간형 이상과 라벨 경계의 애매함에 약합니다(§3.2). 논문 Figure 3에는 경계를 넓게 잡는 라벨링의 예로 NAB가 나옵니다.
- **계산:** 라벨 구간 양옆에 경계에서 멀어질수록 줄어드는 부분 정답(buffer)을 붙여 Range-AUC를 구하고, buffer 길이를 0 ~ 최대 길이로 바꿔 가며 평균합니다.
- **구현:** 저자 공식 저장소(TheDatumOrg/VUS)의 `RangeAUC_volume_opt`·`find_length`를 계산 로직 그대로 옮겼습니다. tqdm·statsmodels 의존성만 numpy로 대체했습니다.
  - PyPI `vus` 패키지는 저자 저장소가 아니고 numpy 1.21.6 고정이라 쓰지 않았습니다.
  - VUS 저장소에는 LICENSE 파일이 없습니다. 같은 저자들의 TSB-UAD 저장소(`TSB_UAD/vus/` 포함, 내용 동일 여부는 미확인)는 Apache 2.0입니다. 출처는 `src/vus.py` 머리말에 명시했습니다.
- **검증 (`scripts/check_metrics.py`):**
  - 저자 파일에 함께 있는 단순 반복문 버전(`RangeAUC_volume_opt_mem`)을 옮겨 25개 무작위 사례에서 비교: 최대 차이 2.2e-16
  - 완벽한 점수 → VUS-ROC·VUS-PR = 1
  - FFT 자기상관 = 직접 계산, 주기 50인 사인파 → `find_length` = 50
  - **저자 원본 코드와 직접 비교 (일회성, 별도 컨테이너에서 원본 + statsmodels 설치 후 실행):** 무작위 30개 사례에서 차이 0, 실제 8개 파일에서 `find_length` 결과와 VUS-ROC·VUS-PR이 모두 일치
- **최대 buffer 길이 = `find_length(파일 시계열)` (저자 기본 규칙):** 자기상관에서 가장 높은 극대의 lag입니다. 극대가 없거나 3~300 범위 밖이면 125입니다.
  - 주의: CPU 데이터는 노이즈가 커서 몇몇 파일은 6~12처럼 짧은 lag가 잡힙니다(`vus_window` 열). 이런 파일은 buffer가 거의 없어 VUS-PR이 시점 단위 PR-AUC와 비슷해집니다.
- **`vus_pr_random`:** 균등분포 무작위 점수의 VUS-PR, 20회 평균. 모델 VUS-PR은 이 값과 비교합니다.
- **참고용:** 시점 단위 PR-AUC(`pr_auc`)와 그 무작위 기준(`pr_auc_random` = 이상 시점 비율, Saito & Rehmsmeier 2015)

#### 기타

| 항목 | 계산 |
|---|---|
| MAE, RMSE | test 전체 윈도우, **정규화된 값(z-score) 기준**. 파일마다 값 크기가 0.1 ~ 90으로 달라 원래 단위로는 평균을 낼 수 없음 |
| flag_rate | test 시점 중 "이상" 판정 비율 (확장 전) |
| delay_median_min | 탐지 지연 (우리 설계): 탐지된 이상 구간마다 "첫 경보 시각 − NAB 이상 시점"(분), 모든 파일을 모아 중앙값. NAB 라벨 구간은 이상 시점(`labels/combined_labels.json`)을 가운데 둔 넓은 구간이라(확인: 시점 앞뒤로 8.3시간씩) 구간 시작이 아니라 이상 시점을 기준으로 함. 음수 = 이상 시점보다 먼저 경보 |
| delay_random_min | 같은 flag_rate로 무작위 판정했을 때의 탐지 지연 (200회). 넓은 구간에서는 경보가 많으면 우연히 구간 앞쪽에서 "탐지"되므로 비교 기준으로 함 |
| TOTAL 행 | TP/FP/FN은 8개 파일 합계로 P/R/F1 계산(micro, f1_random도 같은 방식). 나머지는 파일 평균 (파일마다 점수 크기가 달라 시점을 합쳐 AUC를 계산하지 않음) |

### Baseline 결과 (Step 3)

| 모델 | MAE | RMSE | TP | FP | FN | Precision | Recall | F1 | F1 무작위 | **VUS-PR** | VUS-PR 무작위 | VUS-ROC | PR-AUC | PR-AUC 무작위 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Persistence | 0.823 | 1.369 | 9 | 146 | 1 | 0.058 | 0.900 | 0.109 | 0.067 | **0.223** | 0.203 | 0.535 | 0.198 | 0.177 |
| Moving Average | 0.666 | 1.297 | 9 | 168 | 1 | 0.051 | 0.900 | 0.096 | 0.064 | **0.271** | 0.203 | 0.538 | 0.247 | 0.177 |

(F1 무작위는 각 모델과 같은 flag_rate 기준이라 모델마다 다름)

**관찰**

- **두 baseline 모두 무작위보다 조금 나은 수준입니다.**
  - VUS-PR: Persistence +0.020, Moving Average +0.068
  - F1: Persistence +0.042, Moving Average +0.032
  - 학습 모델은 이 차이를 얼마나 벌리는지로 평가합니다.
- **판정 구간 확장(①)으로 FP가 크게 줄었습니다** (Persistence 425 → 146, Moving Average 532 → 168). 1시간 안에 깜빡이듯 반복되던 판정들이 한 경보로 묶였기 때문입니다. asg 파일은 237 → 66입니다.
- **Recall 0.9는 의미가 거의 없습니다.** NAB 이상 구간이 넓어서(구간당 135 ~ 1,499 시점) 같은 비율로 무작위로 찍어도 거의 모든 구간을 맞힙니다.
- **cc0c53의 레벨 변화 문제는 예상과 다른 모양으로 나타났습니다.** 예측 기반은 마지막 값을 따라가므로 바뀐 구간 전체가 이상으로 잡히지는 않습니다. 대신 바뀐 뒤 노이즈 폭이 train보다 훨씬 커서 작은 흔들림도 임계값을 넘습니다(flag_rate 16.6%). 학습 모델(train 범위를 벗어난 입력)과 LSTM-AE(복원 기반)에서는 원래 우려한 형태가 나타날 수 있어 Step 4에서 다시 확인합니다.
- **asg_misconfiguration의 주기적 스파이크가 FP의 가장 큰 원인입니다.** 스파이크 높이가 임계값 근처이고, Persistence는 스파이크가 시작하는 순간을 예측할 수 없습니다. 주기를 배울 수 있는 학습 모델과 비교할 지점입니다.
- **e47b3b는 이상 구간 이후 원래 수준으로 돌아오는 순간도 FP로 잡힙니다.** 라벨은 상승만 이상으로 표시하므로, 예측 기반 탐지의 구조적 한계입니다.
- fe7f93은 두 모델 모두 놓쳤고, VUS-PR도 무작위보다 낮습니다(EDA에서 "눈에 띄지 않음"으로 분류한 구간).

### 학습 모델 결과 (Step 4)

모두 같은 test set, 같은 임계값 규칙(val 99 백분위)입니다. "학습 안 함"은 같은 구조를 무작위 초기화 그대로 평가한 기준선입니다 (Kim et al. AAAI 2022 §4.1).

| 모델 | MAE | RMSE | TP | FP | F1 | F1 무작위 | flag_rate | **VUS-PR** | VUS-ROC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| Persistence | 0.823 | 1.369 | 9 | 146 | 0.109 | 0.067 | 0.039 | 0.223 | 0.535 | 0.198 |
| Moving Average | 0.666 | 1.297 | 9 | 168 | 0.096 | 0.064 | 0.050 | 0.271 | 0.538 | 0.247 |
| MLP | **0.473** | **1.069** | 9 | 180 | 0.090 | 0.064 | 0.036 | 0.301 | 0.580 | 0.277 |
| RNN | 0.490 | 1.077 | 9 | 179 | 0.091 | 0.066 | 0.039 | 0.297 | 0.586 | 0.273 |
| **LSTM** | 0.492 | 1.071 | 9 | 179 | 0.091 | 0.065 | 0.044 | **0.307** | **0.588** | **0.280** |
| MLP 학습 안 함 | 0.645 | 1.317 | 9 | 183 | 0.089 | 0.062 | 0.045 | 0.271 | 0.547 | 0.247 |
| RNN 학습 안 함 | 0.656 | 1.336 | 9 | 180 | 0.090 | 0.063 | 0.049 | 0.271 | 0.545 | 0.247 |
| LSTM 학습 안 함 | 0.653 | 1.318 | 9 | 174 | 0.093 | 0.063 | 0.049 | 0.271 | 0.543 | 0.247 |

무작위 기준: VUS-PR 0.203, PR-AUC 0.177. 학습 모델은 RevIN 사용, 모든 모델 FN 1 (fe7f93).

**Ablation: RevIN 유무** (`--set model.revin=false --tag norevin`)

| 모델 | RevIN | MAE | FP | F1 | flag_rate | VUS-PR |
|---|---|---|---|---|---|---|
| MLP | ✓ / ✗ | 0.473 / 0.831 | 180 / 147 | 0.090 / 0.108 | 0.036 / 0.147 | 0.301 / 0.331 |
| RNN | ✓ / ✗ | 0.490 / 2.921 | 179 / 140 | 0.091 / 0.113 | 0.039 / 0.275 | 0.297 / 0.282 |
| LSTM | ✓ / ✗ | 0.492 / 3.056 | 179 / 126 | 0.091 / 0.124 | 0.044 / 0.287 | 0.307 / 0.291 |

파일별 VUS-PR (LSTM, RevIN ✓ / ✗): 5f5533 0.355 / 0.101, e47b3b 0.261 / 0.099, cc0c53 0.446 / 0.420, ac20cd 0.369 / 0.527, asg 0.410 / 0.539.

**관찰**

- **학습하면 예측은 확실히 좋아집니다.** MAE 0.47 ~ 0.49로 Moving Average(0.666)와 학습 안 한 모델(~0.65)보다 낮습니다.
- **탐지 성능의 향상은 작습니다.** VUS-PR 0.30 ~ 0.31로, 학습 안 한 모델(0.271)보다 +0.03 ~ 0.04, 무작위(0.203)보다 +0.10입니다. F1은 오히려 baseline보다 낮고(FP 증가), 모든 모델이 무작위 F1보다 +0.03 정도만 높습니다. 예측을 잘하는 것과 이상을 잘 찾는 것이 같지 않다는 점을 보여 줍니다.
- **LSTM ≈ RNN ≈ MLP.** 세 모델의 차이(VUS-PR 0.297 ~ 0.307)는 작습니다. 5개 seed 반복에서는 LSTM이 5번 모두 MLP·RNN보다 높았습니다 (아래 "Seed 반복").
- **학습 안 한 모델 + RevIN은 Moving Average와 같아집니다** (VUS-PR 0.271로 동일). 무작위 가중치의 출력이 0 근처라 역정규화하면 윈도우 평균이 되기 때문입니다. RevIN 없이 학습 안 한 모델도 VUS-PR 0.27, F1 0.105로 baseline과 비슷했습니다. Kim et al.이 지적한 대로, 학습하지 않은 모델도 이 정도 점수를 받으므로 이 값이 비교 기준입니다.
- **RevIN 없는 모델의 F1·FP·일부 VUS-PR이 더 좋아 보이는 것은 착시에 가깝습니다.** 수준이 이동한 파일에서 test의 29 ~ 68%를 연속으로 "이상"으로 판정하면, 그 긴 판정이 한 구간으로 묶여 FP는 적게, TP는 쉽게 세어집니다. 운영에서는 쓸 수 없는 탐지기입니다. 그래서 RevIN을 기본값으로 둡니다. 다만 asg, ac20cd처럼 RevIN이 VUS-PR을 낮춘 파일도 있어 결과를 그대로 보고합니다.
- **asg의 주기적 스파이크는 학습 모델에서도 FP의 대부분입니다** (LSTM 94개 중). 학습 모델의 VUS-PR(0.41)은 Persistence(0.23)보다 높아 점수 순서는 나아졌지만, 고정 임계값에서는 FP가 줄지 않았습니다.
- fe7f93은 모든 모델이 놓쳤습니다.

### LSTM-AE 결과 (Step 5)

| 모델 | TP | FP | FN | Precision | F1 | F1 무작위 | flag_rate | **VUS-PR** | VUS-ROC | PR-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| LSTM (예측 기반) | 9 | 179 | 1 | 0.048 | 0.091 | 0.065 | 0.044 | 0.307 | 0.588 | 0.280 |
| **LSTM-AE** | 8 | **17** | 2 | **0.320** | **0.457** | 0.067 | 0.194 | **0.437** | **0.592** | **0.399** |
| LSTM-AE 학습 안 함 | 8 | 41 | 2 | 0.163 | 0.271 | 0.102 | 0.211 | 0.388 | 0.569 | 0.353 |
| LSTM-AE, RevIN 끔 | 8 | 22 | 2 | 0.267 | 0.400 | 0.092 | 0.320 | 0.393 | 0.554 | 0.363 |

파일별 (LSTM-AE): FN은 24ae8d의 구간 하나와 fe7f93.

| 파일 | FP | flag_rate | VUS-PR | (LSTM VUS-PR) |
|---|---|---|---|---|
| 24ae8d | 3 | 0.035 | 0.456 | 0.372 |
| 53ea38 | 3 | 0.057 | 0.382 | 0.183 |
| 5f5533 | 2 | 0.027 | 0.533 | 0.355 |
| ac20cd | 0 | 0.034 | 0.385 | 0.369 |
| fe7f93 | 1 | 0.004 | 0.046 | 0.061 |
| cc0c53 | 3 | **0.698** | 0.658 | 0.446 |
| e47b3b | 5 | **0.649** | 0.289 | 0.261 |
| asg | **0** | 0.046 | 0.747 | 0.410 |

**관찰**

- **LSTM-AE가 모든 지표에서 가장 좋습니다.** VUS-PR 0.437 (LSTM 0.307), F1 0.457 (FP 179 → 17). asg의 주기적 스파이크 FP가 94개 → 0개로 사라졌습니다. 스파이크 하나는 윈도우 평균 오차에서 희석되고, 반복되는 스파이크 모양 자체는 정상 패턴으로 복원되기 때문으로 보입니다.
- **하지만 장점의 상당 부분은 학습이 아니라 점수 형태에서 옵니다.** 학습하지 않은 LSTM-AE도 VUS-PR 0.388로, 학습한 LSTM(0.307)보다 높습니다. RevIN을 쓴 무작위 모델의 출력은 거의 윈도우 평균이므로, 점수가 "윈도우 안 평균 절대 편차", 즉 최근 W개 시점의 변동 크기가 됩니다. 학습으로 더해진 부분은 +0.049 (0.388 → 0.437)로, 예측 모델이 학습으로 얻은 +0.036과 비슷합니다. 학습하지 않은 모델을 기준선으로 함께 봐야 한다는 Kim et al. (AAAI 2022)의 지적이 그대로 확인된 사례입니다.
  - 따라서 "복원 기반이 예측 기반보다 낫다"가 아니라 "윈도우 단위로 오차를 모은 점수가 시점 하나의 오차보다 낫다"일 가능성이 있습니다. 예측 오차에 평활(EWMA)을 적용한 비교가 필요합니다 (5장 ablation).
- **수준 이동 파일 2개에서는 test의 65 ~ 70%를 이상으로 판정합니다.** 이동 후 노이즈 폭이 z 기준 2배 정도 커져, 복원 오차가 val 기준 임계값(cc0c53: 0.77)을 계속 넘습니다(그림 `results/figures/lstm_ae/rds_cpu_utilization_cc0c53.png`). TOTAL flag_rate 0.194의 대부분이 이 두 파일이고, 나머지 6개 파일은 0.4 ~ 5.7%입니다.
- RevIN을 끄면 4개 파일에서 29 ~ 68%를 판정하고 VUS-PR도 0.393으로 낮아, 예측 모델과 마찬가지로 RevIN을 기본값으로 둡니다.

### Seed 반복 (5개 seed: 42, 1, 2, 3, 4)

`docker compose run --rm secant sh scripts/run_experiments.sh seeds` → `python scripts/summarize_runs.py seeds`. 평균 ± 표준편차.

| 모델 | MAE | FP | F1 | flag_rate | **VUS-PR** | VUS-ROC | PR-AUC |
|---|---|---|---|---|---|---|---|
| MLP | 0.471 ± 0.005 | 183.2 ± 5.2 | 0.089 ± 0.002 | 0.036 ± 0.001 | 0.296 ± 0.004 | 0.580 ± 0.003 | 0.272 ± 0.004 |
| RNN | 0.488 ± 0.007 | 178.6 ± 5.2 | 0.091 ± 0.002 | 0.038 ± 0.001 | 0.297 ± 0.006 | 0.584 ± 0.004 | 0.272 ± 0.006 |
| LSTM | 0.488 ± 0.005 | 183.2 ± 4.6 | 0.089 ± 0.002 | 0.043 ± 0.003 | 0.306 ± 0.003 | 0.586 ± 0.004 | 0.279 ± 0.003 |
| LSTM-AE | – | 21.0 ± 3.4 | 0.413 ± 0.036 | 0.191 ± 0.006 | **0.437 ± 0.001** | 0.594 ± 0.003 | 0.400 ± 0.002 |

- VUS-PR 순위는 5개 seed 모두 LSTM-AE 1위, LSTM 2위입니다. MLP와 RNN은 seed마다 3, 4위가 바뀝니다.
- LSTM > MLP, LSTM > RNN이 5개 seed 모두에서 성립합니다 (부호 검정 양측 p = 0.0625). 차이는 0.01 정도로 작아 "일관된 경향"으로만 보고합니다.
- 결과가 seed에 거의 흔들리지 않으므로(표준편차 0.001 ~ 0.006) 이후 실험은 seed 42 한 번으로 비교해도 순위가 바뀔 가능성은 낮습니다.

### Ablation: 윈도우 길이 W (seed 42)

`sh scripts/run_experiments.sh window` → `python scripts/summarize_runs.py window`. W = 48(4시간)이 기본값이며, test 구간(예측 시점)은 W와 관계없이 같습니다.

| 모델 | W = 24 | W = 48 | W = 96 | W = 192 |
|---|---|---|---|---|
| MLP | 0.279 | 0.301 | 0.332 | 0.373 |
| RNN | 0.277 | 0.297 | 0.345 | 0.411 |
| LSTM | 0.281 | 0.307 | 0.349 | 0.360 |
| LSTM-AE | 0.362 | 0.437 | **0.496** | 0.471 |

(VUS-PR. 같은 순서로 flag_rate — MLP 0.036/0.036/0.044/0.067, RNN 0.034/0.039/0.048/0.076, LSTM 0.039/0.044/0.052/0.073, LSTM-AE 0.154/0.194/0.233/0.278. MAE — MLP 0.451/0.473/0.499/0.646, RNN 0.476/0.490/0.558/0.710, LSTM 0.474/0.492/0.534/0.650)

- **W가 길수록 VUS-PR은 오르고 MAE는 나빠집니다.** 예측 기반에서는 RevIN 통계(윈도우 평균·표준편차)가 긴 과거를 포함하게 되어, 수준이 바뀐 뒤 예측이 늦게 따라가고 오차가 오래 남습니다. 예측은 나빠지지만 이상 구간 근처에서 점수가 높게 유지되어 VUS-PR이 오르는 것으로 봅니다. LSTM W = 192에서는 5f5533(0.355 → 0.471), asg(0.410 → 0.479) 등 여러 파일에서 고르게 올랐습니다.
- **LSTM-AE는 W가 길수록 판정이 길게 이어집니다.** 시점 t의 점수가 직전 W개 시점의 오차라서, 스파이크 하나가 W 시점(W = 192면 16시간) 동안 점수를 높입니다. 이 긴 판정이 한 구간으로 묶여 FP 수가 줄고(17 → 9) F1이 오릅니다(0.457 → 0.643). 구간 단위 F1이 긴 판정을 벌하지 않는 한계이고, VUS-PR은 W = 96 이후 오히려 떨어집니다.
- **기본값 W = 48은 바꾸지 않습니다.** test 결과를 보고 W를 고르면 test set에 맞춘 선택이 되기 때문입니다. W는 ablation 결과로만 보고합니다. 운영 관점에서는 W가 길수록 탐지가 늦고 판정이 길어지는 비용도 있습니다.
- W = 192에서 RNN(0.411)이 LSTM(0.360)보다 높습니다. 긴 문맥에서 LSTM이 유리하리라는 예상과 반대이며, seed 하나의 결과라 반복 확인이 필요합니다.

### Ablation: 이상 점수 평활 (seed 42, span = 48)

LSTM-AE의 장점이 "복원 기반"이라서인지, "점수를 윈도우 단위로 모아서"인지 가리기 위한 실험입니다.
학습한 모델은 그대로 두고 평가만 다시 합니다 (`sh scripts/run_experiments.sh smoothing` → `python scripts/summarize_runs.py smoothing`).

| 모델 | VUS-PR 평활 없음 | EWMA | 윈도우 평균 | F1 평활 없음 | EWMA | 윈도우 평균 |
|---|---|---|---|---|---|---|
| Persistence | 0.223 | 0.319 | 0.329 | 0.109 | 0.225 | 0.356 |
| Moving Average | 0.271 | 0.445 | 0.431 | 0.096 | 0.250 | 0.291 |
| MLP | 0.301 | 0.503 | 0.488 | 0.090 | 0.410 | 0.533 |
| RNN | 0.297 | 0.486 | 0.483 | 0.091 | 0.340 | 0.410 |
| **LSTM** | 0.307 | **0.520** | **0.511** | 0.091 | 0.390 | 0.457 |
| LSTM-AE | 0.437 | 0.493 | 0.485 | 0.457 | **0.593** | 0.516 |
| LSTM 학습 안 함 | 0.271 | 0.447 | 0.433 | 0.093 | 0.219 | 0.326 |
| LSTM-AE 학습 안 함 | 0.388 | 0.439 | 0.420 | 0.271 | 0.410 | 0.390 |

평활하면 모든 모델의 flag_rate가 0.18 ~ 0.25로 오릅니다. 대부분은 수준 이동 파일 2개(cc0c53, e47b3b: 68 ~ 72%) 때문이고, 나머지 6개 파일은 LSTM + EWMA 기준 1.7 ~ 12%입니다.

**EWMA 평활, seed 5개** (`python scripts/summarize_runs.py seeds ewma`)

| 모델 | FP | F1 | flag_rate | **VUS-PR** | VUS-ROC | PR-AUC |
|---|---|---|---|---|---|---|
| MLP | 20.6 ± 1.5 | 0.415 ± 0.016 | 0.219 ± 0.005 | 0.493 ± 0.006 | 0.635 ± 0.005 | 0.460 ± 0.006 |
| RNN | 22.8 ± 4.1 | 0.395 ± 0.037 | 0.207 ± 0.005 | 0.481 ± 0.013 | 0.639 ± 0.003 | 0.446 ± 0.014 |
| **LSTM** | 21.0 ± 2.5 | 0.412 ± 0.027 | 0.223 ± 0.002 | **0.522 ± 0.005** | **0.655 ± 0.002** | **0.484 ± 0.005** |
| LSTM-AE | **9.2 ± 1.8** | **0.590 ± 0.039** | 0.238 ± 0.012 | 0.497 ± 0.003 | 0.618 ± 0.002 | 0.459 ± 0.004 |

**관찰**

- **LSTM-AE의 장점은 대부분 점수를 시간에 걸쳐 모은 효과였습니다.** 예측 오차를 평활하기만 해도 LSTM의 VUS-PR이 0.307 → 0.520으로 올라 LSTM-AE(0.437, 평활 시 0.493)를 넘습니다. 5개 seed 모두에서 LSTM > LSTM-AE, LSTM > MLP, LSTM > RNN입니다 (EWMA 기준).
- **평활은 모든 모델에 크게 도움이 됩니다.** Persistence +0.10, LSTM +0.21. 시점 하나의 오차는 노이즈에 흔들리지만, 이상은 여러 시점에 걸쳐 이어지기 때문입니다. asg의 주기적 스파이크 FP도 LSTM 기준 94 → 3개로 줄었습니다. 파일별로도 고르게 올랐습니다 (LSTM: 5f5533 0.355 → 0.737, asg 0.410 → 0.776, 53ea38 0.183 → 0.451).
- **평활하면 학습 효과가 더 커집니다.** 학습 안 한 LSTM 대비 향상이 평활 없음 +0.036 → EWMA +0.073입니다. 점수가 노이즈에 덜 흔들리면서 예측 정확도의 차이가 드러나는 것으로 보입니다.
- **지표에 따라 1위가 다릅니다.** VUS-PR(주 지표)은 LSTM + EWMA, 구간 단위 F1과 FP는 LSTM-AE + EWMA(F1 0.590, FP 9.2)가 가장 좋습니다. 임계값 하나에서의 경보 품질은 LSTM-AE가, 임계값 전체에 걸친 점수 순서는 LSTM이 낫다는 뜻입니다.
- EWMA와 윈도우 평균의 차이는 작습니다 (VUS-PR 기준 대부분 EWMA가 0.01 정도 높음).
- **기본 설정(평활 없음)은 바꾸지 않습니다.** span = W는 미리 정한 값이고 EWMA는 선행연구 방식이지만, test 결과를 보고 기본값을 바꾸면 test set에 맞춘 선택이 됩니다. 보고서에는 평활 없음과 EWMA를 모두 제시합니다.

### 전이학습: UCR 사전학습 → NAB 추가 학습 (LSTM)

**방법** (`src/ucr.py`, `src/pretrain.py`, `sh scripts/run_experiments.sh pretrain all|similar` → `python scripts/summarize_runs.py pretrain`)

- 데이터: UCR Time Series Anomaly Archive (Wu & Keogh, TKDE 2021) 250개 파일. 파일 이름에 적힌 **이상이 없는 학습 구간만** 사용
  - 파일마다 자기 통계로 z-score, 윈도우 W = 48, h = 1. 파일마다 최대 2,000개 윈도우를 무작위 추출 (긴 파일 쏠림 방지), 학습 구간의 마지막 10%는 val
  - `all`: 250개 파일, train 487,054 / val 49,030 윈도우
  - `similar`: CPU처럼 사람의 활동·하루 주기로 움직이는 신호 13개 (PowerDemand 1~4, Italianpowerdemand 3개, CIMIS44AirTemperature 1~6, DISTORTED·NOISE 변형 제외). train 26,000 / val 2,600 윈도우. 같은 원본 신호에서 나온 파일이 많아(CIMIS 6개는 학습 구간이 같음) 실제로 서로 다른 데이터는 이보다 적음
- 사전학습: NAB와 같은 LSTM(RevIN 포함), batch 256, 최대 30 epoch, patience 3. `all`은 27 epoch(49분, best val 0.0208), `similar`는 17 epoch(best val 0.0235)
- 추가 학습: 사전학습 가중치에서 시작해 NAB 파일마다 기존과 같은 방식으로 학습 (lr 1e-3 / 1e-4 두 가지, seed 5개). "추가 학습 없음"은 사전학습 모델을 그대로 평가 (zero-shot)
- 실험 계획대로 LSTM-AE에는 적용하지 않음. 앞쪽 층 고정(freeze)은 하지 않음

**결과** (seed 5개 평균 ± 표준편차, 추가 학습 없음은 1회)

| 설정 | MAE | VUS-PR 평활 없음 | VUS-PR EWMA | F1 EWMA | FP EWMA |
|---|---|---|---|---|---|
| **NAB만 학습** | 0.488 ± 0.005 | **0.306 ± 0.003** | **0.522 ± 0.005** | 0.412 ± 0.027 | 21.0 ± 2.6 |
| UCR all, 추가 학습 없음 | 0.705 | 0.240 | 0.382 | 0.327 | 31 |
| UCR all + 추가 학습 (lr 1e-3) | **0.459 ± 0.005** | 0.281 ± 0.005 | 0.499 ± 0.006 | 0.451 ± 0.025 | 17.6 ± 1.9 |
| UCR all + 추가 학습 (lr 1e-4) | 0.461 ± 0.001 | 0.274 ± 0.001 | 0.500 ± 0.001 | 0.449 ± 0.007 | 17.6 ± 0.5 |
| UCR similar, 추가 학습 없음 | 0.904 | 0.228 | 0.328 | 0.193 | 65 |
| UCR similar + 추가 학습 (lr 1e-3) | 0.479 ± 0.006 | 0.300 ± 0.005 | 0.497 ± 0.007 | 0.362 ± 0.025 | 26.4 ± 3.1 |
| UCR similar + 추가 학습 (lr 1e-4) | 0.476 ± 0.004 | 0.289 ± 0.002 | 0.494 ± 0.003 | 0.351 ± 0.013 | 27.6 ± 1.7 |

**관찰**

- **가설은 지지되지 않았습니다.** 사전학습은 예측을 좋게 만들었지만(MAE 0.488 → 0.459, `all`), 주 지표인 VUS-PR은 모든 설정에서 NAB만 학습한 LSTM보다 낮습니다 (평활 없음 −0.006 ~ −0.032, EWMA −0.022 ~ −0.028). 차이는 seed 표준편차(0.001 ~ 0.007)보다 큽니다.
- **예측 정확도와 탐지 성능이 다시 반대로 움직였습니다.** 가능한 설명(가설): 다양한 신호를 미리 배운 모델은 처음 보는 모양도 잘 예측하게 되어, 이상 구간의 오차도 함께 작아집니다. 실험 계획에서 LSTM-AE에 사전학습을 적용하지 않은 이유와 같은 현상이 예측 모델에서도 나타난 것으로 봅니다. 직접 확인하지는 않았습니다.
- `all` + EWMA는 F1이 오르고(0.412 → 0.451) FP가 줄었지만(21.0 → 17.6), 임계값 하나에서의 결과이고 VUS-PR은 낮아 개선으로 보지 않습니다.
- **CPU와 비슷한 신호만 쓴 `similar`도 나아지지 않았습니다.** 평활 없음 기준 `all`보다는 덜 나빴지만(0.300 vs 0.281), NAB만 학습한 것보다 낮습니다. 데이터가 적고 서로 겹쳐(13개 파일, 실제 원본 신호는 3종) 효과를 보기 어려웠을 수 있습니다.
- **추가 학습 없이 그대로 쓰면 크게 나쁩니다** (MAE 0.705 / 0.904, Persistence 0.823과 비슷하거나 더 나쁨). UCR은 심전도·호흡·보행 같은 고주파 생체 신호가 대부분이고 NAB는 5분 간격이라, 윈도우 48개가 담는 시간 길이와 신호 모양이 크게 다릅니다. 그래서 그대로는 옮겨지지 않는 것으로 봅니다.
- 학습률을 1e-4로 낮춰도(사전학습 지식을 더 보존) 결과는 거의 같습니다.

### 앙상블: LSTM + LSTM-AE (seed 5개)

**방법** (우리 설계, `src/ensemble.py`, `sh scripts/run_experiments.sh ensemble` → `python scripts/summarize_runs.py extra`)

1. 같은 seed로 학습한 LSTM과 LSTM-AE의 val·test 이상 점수를 각각 계산 (평활 설정이 있으면 모델별로 먼저 평활)
2. 모델별로 val 점수(정상 시점)의 평균·표준편차로 정규화. 두 모델의 점수 크기가 달라 그대로 더할 수 없기 때문이며, test 정보는 쓰지 않음
3. 정규화한 두 점수의 평균을 이상 점수로 사용. 임계값·채점은 다른 모델과 같음

예측 기반(시점 하나의 예측 오차)과 복원 기반(윈도우 전체의 복원 오차)은 서로 다른 종류의 이상에 반응하므로, 합치면 서로 보완할 것이라는 가설입니다.

| 모델 | 평활 | FP | F1 | flag_rate | **VUS-PR** | VUS-ROC | PR-AUC |
|---|---|---|---|---|---|---|---|
| LSTM | 없음 | 183.2 ± 4.6 | 0.089 ± 0.002 | 0.043 ± 0.003 | 0.306 ± 0.003 | 0.586 ± 0.004 | 0.279 ± 0.003 |
| LSTM-AE | 없음 | 21.0 ± 3.4 | 0.413 ± 0.036 | 0.191 ± 0.006 | **0.437 ± 0.001** | 0.594 ± 0.003 | **0.400 ± 0.002** |
| 앙상블 | 없음 | 99.6 ± 16.8 | 0.154 ± 0.024 | 0.157 ± 0.003 | 0.418 ± 0.002 | **0.605 ± 0.001** | 0.382 ± 0.003 |
| LSTM | EWMA | 21.0 ± 2.6 | 0.412 ± 0.027 | 0.223 ± 0.002 | 0.522 ± 0.005 | **0.655 ± 0.002** | 0.484 ± 0.005 |
| LSTM-AE | EWMA | **9.2 ± 1.8** | **0.590 ± 0.039** | 0.238 ± 0.012 | 0.497 ± 0.003 | 0.618 ± 0.002 | 0.459 ± 0.004 |
| **앙상블** | EWMA | 14.0 ± 2.2 | 0.502 ± 0.035 | 0.252 ± 0.007 | **0.540 ± 0.006** | 0.643 ± 0.002 | **0.502 ± 0.005** |

**관찰**

- **EWMA를 함께 쓰면 앙상블이 VUS-PR 1위입니다** (0.540, 전체 실험 중 가장 높음). 5개 seed 모두에서 LSTM + EWMA와 LSTM-AE + EWMA보다 높습니다. F1·FP는 두 모델의 중간입니다.
- **평활 없이는 앙상블이 LSTM-AE 단독보다 낮습니다** (0.418 vs 0.437, 5개 seed 모두). 평활하지 않은 LSTM 점수는 노이즈가 커서, 섞으면 LSTM-AE 점수를 흐리는 것으로 봅니다. 평활로 두 점수의 노이즈 수준이 비슷해진 뒤에야 보완 효과가 나타납니다.
- 다만 VUS-ROC는 LSTM + EWMA가 더 높아(0.655 vs 0.643), 모든 지표에서 앞서는 것은 아닙니다.
- 앙상블도 기본 설정으로 채택하지 않고 실험 결과로만 보고합니다 (test 결과로 설정을 고르지 않음).

### 탐지 지연 (실용성)

`sh scripts/run_experiments.sh delay` → `python scripts/summarize_runs.py delay`. LSTM·LSTM-AE·앙상블은 seed 5개 평균 ± 표준편차, 나머지는 seed 42. 지연 단위는 분, 데이터 간격은 5분.

| 모델 | 평활 | **탐지 지연** | 무작위 판정의 지연 | TP / FN | FP | Precision | F1 | VUS-PR |
|---|---|---|---|---|---|---|---|---|
| Persistence | 없음 | −425 | −465 | 9 / 1 | 146 | 0.058 | 0.109 | 0.223 |
| LSTM | 없음 | −439 ± 19 | −479 ± 2 | 9 / 1 | 183.2 | 0.047 | 0.089 | 0.306 |
| LSTM-AE | 없음 | −52 ± 46 | −522 ± 3 | 8 / 2 | 21.0 | 0.279 | 0.413 | 0.437 |
| 앙상블 | 없음 | −382 ± 96 | −520 | 9 / 1 | 99.6 | 0.085 | 0.154 | 0.418 |
| Persistence | EWMA | −107.5 | −520 | 8 / 2 | 53 | 0.131 | 0.225 | 0.319 |
| LSTM | EWMA | −51 ± 43 | −525 | 8 / 2 | 21.0 | 0.278 | 0.412 | 0.522 |
| LSTM-AE | EWMA | **+34.5 ± 7.6** | −525 | 8 / 2 | **9.2** | **0.469** | **0.590** | 0.497 |
| 앙상블 | EWMA | **−18.0 ± 1.1** | −525 | 8 / 2 | 14.0 | 0.367 | 0.502 | **0.540** |

(Moving Average, MLP, RNN: `results/metrics/summary_delay.csv`)

**관찰**

- **경보가 많은 모델의 "이른 탐지"는 우연입니다.** 평활 없는 예측 모델은 이상 시점보다 7시간가량 먼저 경보를 울리는 것처럼 보이지만(−425 ~ −439분), 같은 비율의 무작위 판정(−465 ~ −479분)과 비슷합니다. 넓은 라벨 구간(이상 시점 앞 8.3시간부터) 앞쪽에서 오경보가 우연히 걸린 것이고, 이상을 미리 알아챈 것이 아닙니다. Recall 0.9가 의미 없는 것과 같은 이유입니다.
- **평활한 모델은 실제 이상 시점 근처에서 경보를 울립니다.** 무작위 기준(−525분)과 달리 이상 시점 ±1시간 안입니다. 경보가 이상과 관련 있다는 뜻입니다.
  - LSTM-AE + EWMA: 이상 시점 후 약 **35분** (7 시점)에 첫 경보. seed 사이 차이도 작음(± 8분)
  - 앙상블 + EWMA: 이상 시점 **18분 전** (± 1분). 단, NAB 이상 시점 자체가 사람이 표시한 시각이라 수십 분 단위의 앞뒤 차이는 라벨 오차 범위일 수 있습니다
  - LSTM + EWMA: −51분이지만 seed 사이 차이가 커서(± 43분) 안정적이지 않음
- **실용성 요약 (가장 경보 품질이 좋은 LSTM-AE + EWMA, seed 5개 평균)**: 이상 구간 10개 중 8개를 이상 시점 후 약 35분 안팎에 탐지, 오경보 9.2개(test 기간 약 64 서버·일 → 서버 한 대당 약 일주일에 한 번), 울린 경보의 약 47%가 진짜. 단, 수준 이동 파일 2개의 긴 연속 경보는 FP 몇 개로만 세어지므로 실제 운영 부담은 이보다 큽니다 (2장 LSTM-AE 결과).

### Ablation: 학습·모델 설정 (seed 42)

`sh scripts/run_experiments.sh ablation` → `python scripts/summarize_runs.py ablation`. 하나씩 바꾸고 나머지는 기본값. seed 하나의 결과라, seed 표준편차(VUS-PR 0.003 ~ 0.006)의 2 ~ 3배보다 작은 차이는 의미를 두지 않습니다.

| 모델 | 설정 | MAE | VUS-PR 평활 없음 | VUS-PR EWMA | F1 평활 없음 | FP 평활 없음 |
|---|---|---|---|---|---|---|
| LSTM | 기본 (h 1, clip 1.0, dropout 0.2, early stopping) | 0.492 | 0.307 | 0.520 | 0.091 | 179 |
| LSTM | horizon h = 3 | 0.497 | 0.335 | 0.529 | 0.130 | 120 |
| LSTM | horizon h = 6 | 0.506 | **0.364** | 0.509 | **0.254** | **45** |
| LSTM | gradient clipping 없음 | 0.496 | 0.307 | 0.525 | 0.087 | 187 |
| LSTM | dropout 0 | 0.492 | 0.310 | 0.536 | 0.094 | 172 |
| LSTM | early stopping 없음 (100 epoch, 마지막 가중치) | **0.573** | 0.306 | 0.505 | 0.093 | 175 |
| LSTM | 임계값 평균 + 3σ | 0.492 | 0.307 | – | 0.091 | 178 |
| LSTM-AE | 기본 (latent 16) | – | 0.437 | 0.493 | 0.457 | 17 |
| LSTM-AE | latent 8 | – | 0.441 | 0.498 | 0.410 | 21 |
| LSTM-AE | latent 32 | – | 0.440 | 0.497 | 0.421 | 20 |
| LSTM-AE | 임계값 평균 + 3σ | – | 0.437 | – | 0.410 | 21 |

임계값 방식은 다른 모델도 비슷합니다 (F1 차이 0.01 이내, `results/metrics/<model>_meanstd.csv`). VUS-PR은 임계값과 무관해 값이 같습니다.

**관찰**

- **horizon h를 늘리면 평활 없이도 탐지가 좋아집니다** (VUS-PR 0.307 → 0.364, FP 179 → 45). 이상 점수가 h개 미래 시점 오차의 평균이라, 점수를 여러 시점에 걸쳐 모으는 효과가 생기기 때문입니다. EWMA를 적용하면 차이가 사라져(0.509 ~ 0.529), 평활 ablation과 같은 결론(점수를 모으는 것이 중요)을 다른 방법으로 확인한 셈입니다.
- **early stopping을 빼면 overfitting이 확인됩니다**: MAE 0.492 → 0.573 (test 예측이 나빠짐). 탐지 지표는 평활 없음에서 거의 같고 EWMA에서는 낮아졌습니다(0.520 → 0.505).
- **gradient clipping, latent 크기, 임계값 방식은 큰 차이가 없습니다.** clipping은 기본 lr(1e-3)에서는 필요 없었고, 더 큰 lr(3e-3)의 RNN에서 효과가 나타났습니다(2장 학습 코드 점검).
- dropout 0은 seed 42에서 EWMA +0.016(0.536)이었지만, seed 5개로 반복하니 0.522 ± 0.010으로 기본값(0.522 ± 0.005)과 같았습니다 → seed 하나의 우연. 아래 표 참고.

**seed 반복 (5개: 42, 1, 2, 3, 4)** — seed 42에서 차이가 컸던 설정만 (`sh scripts/run_experiments.sh ablation_seeds` → `python scripts/summarize_runs.py extra`)

| 설정 | MAE | VUS-PR 평활 없음 | VUS-PR EWMA | FP 평활 없음 |
|---|---|---|---|---|
| LSTM 기본 (h 1, dropout 0.2) | 0.488 ± 0.005 | 0.306 ± 0.003 | 0.522 ± 0.005 | 183.2 ± 4.6 |
| h = 3 | 0.499 ± 0.003 | 0.333 ± 0.001 | 0.524 ± 0.005 | 108.4 ± 12.8 |
| h = 6 | 0.519 ± 0.008 | **0.367 ± 0.003** | 0.516 ± 0.006 | **49.6 ± 4.0** |
| dropout 0 | 0.492 ± 0.008 | 0.302 ± 0.005 | 0.522 ± 0.010 | 181.6 ± 6.3 |

- h = 3, 6은 평활 없음에서 5개 seed 모두 기본값보다 높습니다. EWMA에서는 차이가 없습니다 (h = 3이 4/5, h = 6이 2/5 seed에서 높음) → "점수를 시간에 걸쳐 모으는 효과"라는 해석과 맞습니다.
- dropout 0은 어느 쪽에서도 기본값과 차이가 없습니다.

---

## 4. 주요 설계 결정

| 결정 | 이유 |
|---|---|
| 시간 순서대로 train/val/test 분할 (셔플 X) | 미래 정보로 과거를 학습하는 누수 방지 |
| 정규화 통계는 train 구간에서만 계산 | 테스트 데이터 정보 누수 방지 |
| 이상 판정 = 이상 점수(예측 오차 또는 복원 오차) > 임계값 | 정상 패턴을 학습한 모델이 크게 빗나가는 지점이 이상 (강의 슬라이드 8) |
| 탐지 평가는 이상 구간(window) 단위 | 이상 라벨이 매우 적어 점 단위 F1은 불안정 |
| 모델과 탐지 규칙 분리 (`models/` vs `detect.py`) | 모델 × 임계값 방식 조합 실험을 코드 수정 없이 수행. 예측 기반·복원 기반도 같은 탐지 코드로 비교 |
| test = 마지막 40% (방법 A) | test 이상 구간을 5개 → 10개로 늘려 평가 신뢰도 확보. 모든 실험은 이 test set으로 비교 (3장) |
| train·val 안의 이상 구간은 마스킹 (학습·임계값 계산에서 제외) | LSTM-AE가 이상까지 잘 복원하도록 배우면 복원 오차가 커지지 않아 탐지가 안 됨. 공정한 비교를 위해 모든 모델에 똑같이 적용. test 라벨은 채점에만 사용 |
| 파일마다 모델을 따로 학습 | 서버마다 정상 패턴이 다름. Hundman et al. (2018)의 채널별 모델과 같은 방식 |
| 학습 모델에 RevIN 적용 (기본값) | test에서 값 수준이 학습 범위를 벗어나는 파일이 있음. tanh 기반 RNN/LSTM은 이를 따라가지 못해 test 대부분을 이상으로 판정. 끈 결과는 ablation으로 보고 |
| 윈도우 길이 W = 48 유지 | W ablation에서 긴 W의 VUS-PR이 더 높았지만, test 결과로 설정을 고르면 test set에 맞춘 선택이 됨. ablation으로만 보고 |
| 기본 설정은 평활 없음으로 유지 | 평활 ablation에서 평활한 쪽이 더 좋았지만, 기본값을 test 결과로 바꾸지 않음. 보고서에는 두 설정을 모두 제시 |
| 주 지표 VUS-PR, 구간 단위 F1은 보조 | 구간 단위 F1은 길게 이어진 판정을 한 구간으로 세어 FP가 적게 보임 (RevIN 끔, 긴 W의 LSTM-AE에서 확인) |
| 학습하지 않은 모델을 기준선으로 보고 (`--untrained`) | Kim et al. (AAAI 2022) §4.1. 학습 효과를 분리해서 보기 위함 |
| overfitting은 dropout, early stopping, weight decay로 대응 | Autoencoder는 overfitting 해결 도구가 아니라 이상 탐지 방식으로 사용. overfitting 여부는 먼저 train/val loss 곡선으로 확인 |

---

## 5. 실험 계획

모든 비교는 같은 test set(3장의 방법 A)에서 합니다. 평가 기준을 먼저 고정해야 모델 간 차이를 믿을 수 있기 때문입니다.

1. **Baseline 비교**: 예측 기반 5개 모델의 예측 성능(MAE/RMSE) 및 탐지 성능(Precision/Recall/F1). 처음부터 NAB로만 학습한 LSTM이 이후 실험의 기준
   - 주 지표는 VUS-PR. 무작위 점검(`vus_pr_random`, `f1_random`)과 **학습하지 않은(무작위 초기화) 모델 기준선**(Kim et al. 2022 §4.1)을 함께 보고
2. **사전학습-추가 학습 (transfer learning)**
   - 가설: NAB 학습 데이터가 적으므로, UCR anomaly archive로 사전학습한 뒤 NAB로 추가 학습하면 성능이 오른다
   - 비교: NAB만 학습한 LSTM vs UCR 사전학습 + NAB 추가 학습 LSTM
   - 실패하면 원인 분석: 데이터 모양 차이(UCR은 규칙적으로 반복되는 생체 신호 위주, CPU는 불규칙한 스파이크·레벨 변화), 시간 척도 차이, loss 곡선(수렴 속도, 최종 오차)
   - 개선 시도: CPU와 비슷한 UCR 파일(전력 수요, 기온 등)만 사용, 앞쪽 층 고정(freeze), 추가 학습 learning rate 낮추기
   - LSTM-AE에는 적용하지 않음 (다양한 신호를 미리 배우면 이상까지 잘 복원할 위험)
   - 성공·실패와 관계없이 결과를 그대로 보고
   - **완료 (2장)**: 가설 지지 안 됨. MAE는 좋아지지만 VUS-PR은 낮아짐. similar, lr 1e-4도 마찬가지. freeze는 하지 않음
3. **예측 기반 vs 복원 기반**: LSTM vs LSTM-AE 탐지 성능 비교 (같은 데이터 분할, 같은 임계값 방식) — 완료 (2장). LSTM-AE 우세, 단 학습 안 한 LSTM-AE도 높아 점수 형태의 효과를 분리해야 함
   - 예측 오차를 평활한 LSTM과 비교 — 완료 (2장 "Ablation: 이상 점수 평활"). 평활하면 LSTM이 LSTM-AE보다 높음
4. **(선택) 앙상블**: 두 이상 점수를 정규화해 합친 점수로 탐지 — 완료 (2장). EWMA와 함께 쓰면 VUS-PR 0.540으로 가장 높음
5. **Ablation**:
   - 윈도우 길이 W (완료, 2장)
   - 예측 horizon h (예측 기반만) (완료, 2장)
   - LSTM-AE latent 크기 (복원 기반만) (완료, 2장)
   - 오차 평활 유무 (완료, 2장)
   - 정적 vs 동적 임계값 → 정적 두 방식(백분위 vs 평균 + 3σ)만 비교 (완료, 2장). 동적 임계값(Hundman et al. 2018)은 하지 않음
   - gradient clipping 유무 (완료, 2장)
   - RevIN 유무 (완료, 2장 결과)
   - seed 반복 (완료, 2장)
   - dropout / early stopping 유무 (overfitting 대응 효과) (완료, 2장)

---

## 6. 참고문헌

- Lavin & Ahmad (2015). *Evaluating Real-time Anomaly Detection Algorithms: the Numenta Anomaly Benchmark.*
- Malhotra et al. (2015). *Long Short Term Memory Networks for Anomaly Detection in Time Series.* ESANN.
- Malhotra et al. (2016). *LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection.* ICML Anomaly Detection Workshop. arXiv:1607.00148.
- Wu & Keogh (2021). *Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress.* IEEE TKDE.
- Hundman et al. (2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.* KDD. (구간 단위 채점 규칙 §4.1, 구현 github.com/khundman/telemanom)
- Kim et al. (2022). *Towards a Rigorous Evaluation of Time-series Anomaly Detection.* AAAI 36(7): 7194-7201. (학습하지 않은 모델 기준선 §4.1)
- Kim T., Kim J., Tae Y., Park C., Choi J.-H., Choo J. (2022). *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift.* ICLR. (구현 github.com/ts-kim/RevIN)
- Karpathy (2019). *A Recipe for Training Neural Networks.* karpathy.github.io/2019/04/25/recipe (작은 배치 overfit 점검)
- Paparrizos et al. (2022). *Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection.* PVLDB 15(11): 2774-2787. (구현 github.com/TheDatumOrg/VUS)
- Tatbul et al. (2018). *Precision and Recall for Time Series.* NeurIPS.
- Saito & Rehmsmeier (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE 10(3): e0118432.
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory.* Neural Computation.
