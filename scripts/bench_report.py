"""Build the compute budget report from the benchmark and pytest evidence."""

import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_compute import BUDGET, DATASETS, LEARNED_MODELS, ROOT


MODELS = {
    "mlp": "MLP",
    "rnn": "Vanilla RNN",
    "lstm": "LSTM",
    "mlp_ae": "MLP-AE",
    "lstm_ae": "LSTM-AE",
    "context_lstm": "Context LSTM",
}
SOURCES = {
    "taxi": "NAB nyc_taxi", "ec2": "NAB ec2_cpu_utilization_fe7f93",
    "temperature": "NAB machine_temperature_system_failure", "sine50k": "합성 sine50k",
}
MINUTES = {"taxi": 30, "ec2": 5, "temperature": 5, "sine50k": 1}


def table(headers, rows):
    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join((row(headers), row(["---"] * len(headers)), *(row(cells) for cells in rows)))


def cell(row):
    if row.status == "error":
        return "오류"
    status = " †" if row.status == "time_limit" else ""
    return f"{row.seconds:.2f} / {row.val_loss:.4g}{status}"


def measured_tables(training, system):
    reference = training[training.profile == "reference"].set_index(["dataset", "model", "device"])
    datasets = system["datasets"]
    source_table = table(
        ["원본", "간격(분)", "사용 시점", "train·val·test 이상 시점"],
        [
            (SOURCES[key], MINUTES[key], f"{info['rows']:,}", " · ".join(
                str(info["splits"][split]["anomalies"]) for split in ("train", "val", "test")
            ))
            for key, info in datasets.items()
        ],
    )
    reference_table = table(
        ["모델", *(SOURCES[data].split(" ")[-1] for data in DATASETS)],
        [
            (MODELS[model], *(f"{cell(reference.loc[(data, model, 'cpu')])} · "
                              f"{cell(reference.loc[(data, model, 'mps')])}" for data in DATASETS))
            for model in LEARNED_MODELS
        ],
    )
    factors = (
        ("taxi", "reference", "taxi 기준"),
        ("taxi", "batch64", "배치 64"),
        ("taxi", "batch256", "배치 256"),
        ("taxi", "w96", "창 96"),
        ("taxi", "hidden64", "은닉 64"),
        ("taxi", "epochs40", "상한 40 epoch"),
        ("sine50k", "reference", "sine50k 기준"),
        ("sine50k", "cap2500", "창 2,500개"),
        ("sine50k", "uncapped", "창 전체 사용"),
    )
    cpus = training[training.device == "cpu"].set_index(["dataset", "profile", "model"])
    factors_table = table(
        ["CPU에서 하나만 변경", *MODELS.values()],
        [(name, *(cell(cpus.loc[(data, profile, model)]) for model in LEARNED_MODELS))
         for data, profile, name in factors],
    )
    days_table = table(
        ["원본", "하루 창 W", "모델", "고정 48", "하루 창", "하루 창 val 창 수"],
        [(data, datasets[data]["day_window"], MODELS[model],
          cell(cpus.loc[(data, "short48", model)]), cell(cpus.loc[(data, "day", model)]),
          f"{cpus.loc[(data, 'day', model), 'val_windows']:,.0f}")
         for data in DATASETS[1:] for model in LEARNED_MODELS],
    )
    return reference, cpus, source_table, reference_table, factors_table, days_table


def duration(seconds):
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours}시간 {minutes:02d}분" if hours else f"{minutes}분"


def report():
    evidence = ROOT / "eda" / "bench_compute"
    training = pd.read_csv(evidence / "training.csv")
    cpu_throughput = pd.read_csv(evidence / "throughput.csv")
    routes = pd.read_csv(evidence / "budget_throughput.csv")
    routed_jobs = pd.read_csv(evidence / "budget_jobs.csv")
    contract = pd.read_csv(evidence / "contract_coverage.csv")
    short_fit = pd.read_csv(evidence / "contract_short_fit.csv")
    system = json.loads((evidence / "environment.json").read_text())
    tests = (evidence / "pytest.log").read_text()
    passed = int(re.search(r"(\d+) passed", tests)[1])
    _, cpus, sources, reference, factors, days = measured_tables(training, system)

    cpu = routes.set_index("routing").loc["cpu_only"]
    cpu_label = f"CPU {cpu.cpu_processes:.0f}프로세스 × {cpu.cpu_threads:.0f}스레드"
    labels = {"cpu_only": cpu_label, "mps_only": "MPS 1프로세스", "cpu_mps": "CPU 3프로세스 + MPS 1프로세스"}
    eligible = routes.query("completed == jobs and slowest_job_seconds <= 60")
    fastest = eligible.loc[eligible.jobs_per_minute.idxmax()]
    recommendation = labels[fastest.routing]
    recommended_rows = routed_jobs[routed_jobs.routing == fastest.routing]
    estimates = table(
        ["시계열 N", "학습 횟수", "권장 실행 추정", "CPU만 실행 추정", "MPS만 실행 추정"],
        [
            (n, f"{n * 18:,}", duration(n * 18 * 60 / fastest.jobs_per_minute),
             duration(n * 18 * 60 / cpu.jobs_per_minute),
             duration(n * 18 * 60 / routes.set_index("routing").loc["mps_only", "jobs_per_minute"]))
            for n in (10, 30, 100)
        ],
    )
    recommendation_table = table(
        ["모델", "장치", "taxi", "ec2", "temperature", "sine50k", "최장 1회(초)"],
        [
            (MODELS[model], rows.device.iloc[0].upper(),
             *(cell(rows.loc[data]) for data in DATASETS), f"{rows.seconds.max():.2f}")
            for model in LEARNED_MODELS
            for rows in [recommended_rows[recommended_rows.model == model].set_index("dataset")]
        ],
    )
    blocked = contract[(contract.train_w48 == 0) | (contract.val_w48 == 0)]
    short_table = table(
        ["계약 시계열", "val 최장 정상 연속 구간", "W=48 val 창", "W=16 val 창", "W=16 CPU 최장 1회(초)"],
        [(f"{row.dataset}/{row.series}", int(row.longest_normal_val), int(row.val_w48), int(row.val_w16),
          f"{short_fit[short_fit.series == row.series].seconds.max():.2f}")
         for row in blocked.itertuples()],
    )
    throughput_headers = ["실행 방식", "완료", "묶음 실시간(초)", "분당 완료", "1회 중앙값(초)", "최장 1회(초)"]
    throughput_table = table(
        throughput_headers,
        [
            (f"CPU {r.processes} × {r.threads}", f"{r.completed}/{r.jobs}", f"{r.batch_seconds:.2f}",
             f"{r.jobs_per_minute:.2f}", f"{r.median_job_seconds:.2f}", f"{r.slowest_job_seconds:.2f}")
            for r in cpu_throughput.itertuples()
        ],
    )
    budget_table = table(
        throughput_headers,
        [
            (labels[r.routing],
             f"{r.completed}/{r.jobs}", f"{r.batch_seconds:.2f}", f"{r.jobs_per_minute:.2f}",
             f"{r.median_job_seconds:.2f}", f"{r.slowest_job_seconds:.2f}")
            for r in routes.itertuples()
        ],
    )
    cpu_reference = training.query("profile == 'reference' and device == 'cpu'")
    mps_reference = training.query("profile == 'reference' and device == 'mps'")
    normalized = cpu_reference.merge(mps_reference, on=["dataset", "model"], suffixes=("_cpu", "_mps"))
    delta = (normalized.val_loss_cpu - normalized.val_loss_mps).abs().max()
    compared = recommended_rows.merge(training.query("profile == 'reference'"),
                                     on=["dataset", "model", "seed", "device"], suffixes=("_40", "_20"))
    improvement = (1 - compared.val_loss_40 / compared.val_loss_20) * 100
    largest = compared.loc[improvement.idxmax()]
    improved = (improvement > 1e-3).sum()
    worse = (improvement < -1e-3).sum()
    cap_ref = cpu_reference.query("dataset == 'sine50k'").set_index("model").val_loss
    cap = (training.query("profile == 'uncapped' and status != 'time_limit'")
           .set_index("model").val_loss)
    cap_change = ((1 - cap / cap_ref).dropna() * 100)
    cap_best = cap_change.idxmax()
    day_limit = sum(training.query("profile == 'day'").status == "time_limit")
    non_day_limit = sum(training.query("profile != 'day'").status == "time_limit")
    failures = training[training.status == "error"]
    exclusions = (f"전체 {len(training)}회 중 학습 오류 {len(failures)}회, 시간 제한 도달은 하루 창 "
                  f"{day_limit}회와 그 외 {non_day_limit}회였다.")
    temperature = system["datasets"]["temperature"]
    duplicate_count = temperature["raw_rows"] - temperature["rows"]
    when_large = (
        f"같은 원본·모델·장치·seed의 20 epoch 상한과 비교해 {len(compared)}회 중 {improved}회에서 "
        f"40 epoch 상한의 val MSE가 0.001% 이상 낮았고, 악화는 {worse}회였다. "
        f"가장 큰 개선은 {largest.dataset}의 {MODELS[largest.model]}에서 {improvement.max():.1f}%였다. "
        f"상한을 없애고 제한 안에 완료한 합성 실행에서는 {MODELS[cap_best]} 개선 폭이 "
        f"{cap_change[cap_best]:.1f}%로 가장 컸다."
    )
    tail = (
        "이 장비에서는 CPU 실행이 가장 빨랐다." if fastest.routing == "cpu_only" else
        f"MPS를 사용할 수 없으면 {cpu_label}로 실행한다."
    )
    return f"""# SECANT 계산 예산 실측

1. **{recommendation}**에서 24개 학습을 {fastest.batch_seconds:.2f}초에 마쳤다. MPS는 PyTorch에서 Apple GPU를 쓰는 장치다. 학습 1회 중앙값은 {fastest.median_job_seconds:.2f}초, 관측 최댓값은 {fastest.slowest_job_seconds:.2f}초였다.
2. 창 {BUDGET.window}시점, 은닉 {BUDGET.hidden}, 배치 {BUDGET.batch_size}, 정상 학습 창 최대 {BUDGET.train_cap:,}개를 공통 시작값으로 쓴다. 선택한 창을 최대 {BUDGET.epochs}번 훑는다. 1분 간격에서 하루 전체는 1,440시점이라 연산이 비싼 순환 모델에는 고정 창을 쓴다.
3. 시계열 10·30·100개에 모델 6종을 seed 3개로 학습하면 각각 {duration(180 * 60 / fastest.jobs_per_minute)}·{duration(540 * 60 / fastest.jobs_per_minute)}·{duration(1800 * 60 / fastest.jobs_per_minute)}으로 추정한다.

## 실측

RQ1~3의 예측·복원·맥락 모델을 같은 예산 안에서 비교할 수 있는지 확인했다. 데이터 계약 폴더가 비어 있던 시점에 측정을 시작해 아래 대용 데이터를 고정했다. Apple M5 10코어, 메모리 24GB, Python {system['python']}, PyTorch {system['torch']}에서 실행했다. NAB 이상 구간을 읽어 시간순으로 60%/20%/20% 분할했다. 머신 온도는 시간순으로 정렬하고 동시간 값의 평균을 써서 중복 {duplicate_count}행을 합쳤다. 합성 데이터는 일·주 사인파와 고정 seed의 가우스 잡음으로 만들었다.

{sources}

epoch은 선택한 학습 창을 한 바퀴 보는 단위다. 배치는 한 번에 처리하는 창 수이며, 예를 들어 배치 128에서는 128개 창으로 가중치를 한 번 갱신한다. 은닉 크기는 모델 내부 상태 차원 수다. seed는 무작위 초기화와 창 추출을 재현하는 정수다. MSE는 평균 제곱 오차로, 오차가 2이면 제곱 오차는 4다.

### 장치 비교

각 칸은 **CPU 초 / val MSE · MPS 초 / val MSE**다. seed 0, 스레드 1, 최대 20 epoch, 정상 학습 창 5천 개 상한으로 고정했다. 시간은 준비된 프로세스에서 모델 생성부터 검증·최적 가중치 복원·장치 동기화까지 잰 값이다. 검증(`val`) 손실은 정상 창 기준으로 계산했다. 예측의 목적함수는 다음 시점 MSE, 복원의 목적함수는 창 전체 MSE다. 마지막 좌표의 val MSE도 원자료에 별도로 기록했다. 초기 프로세스 및 장치 준비 시간은 별도 기록했다.

{reference}

동일 설정에서 CPU와 MPS 사이 val MSE 차이는 절댓값으로 최대 {delta:.3g}였다.

### 설정별 비교

각 칸은 **초 / val MSE**다. taxi에서 배치, 창 길이, 은닉 크기, epoch 상한을 하나씩 바꿨다. 합성 5만 시점에서 학습 창 상한을 바꿨다. 상한을 넘는 정상 창은 seed로 고정해 비복원 무작위 추출하고, epoch마다 순서를 섞었다.

{factors}

아래는 하루 창의 비용을 보기 위해 CPU에서 양쪽 모두 최대 **3 epoch**으로 실행한 결과다. taxi는 하루가 48시점이라 위 기준과 같은 길이다. †는 약 50초 후 다음 학습 배치에서 중단을 판단하고 진행 중인 epoch의 검증을 마친 결과다. 완료 epoch과 창 수가 다를 수 있어 설정별 손실의 최종 순위로 해석하기 어렵다. W가 다르면 경계에서 빠지는 정상 검증 시점도 달라지고, 복원 목적함수가 평균하는 좌표 수도 달라진다. {exclusions}

{days}

### 스레드 및 프로세스 처리량

CPU 스레드는 프로세스 안에서 PyTorch가 연산에 사용하는 실행 단위다. 예를 들어 CPU 4 × 1은 학습 프로세스 4개를 각 1스레드로 돌린다. 첫 표의 각 행은 상한 20 epoch로 같은 18개 작업(모델별 3개, seed 0·1·2와 네 원본을 순환)을 처리했다. 묶음 실시간은 새 프로세스 실행, 파일 읽기와 준비, 학습, 프로세스 종료를 포함한다.

{throughput_table}

두 번째 표는 최대 40 epoch로 설정하고 네 원본 × 6개 모델을 seed 0으로 전부 실행한 결과다. CPU 경로는 위 표에서 가장 빠른 CPU 구성을 이어 썼다. 혼합 경로는 LSTM 계열을 MPS에, MLP·Vanilla RNN·MLP-AE를 CPU에 동시에 배정했다.

{budget_table}

## 추천 설정

| 항목 | 설정 |
| --- | --- |
| 창·은닉·배치 | W={BUDGET.window}, hidden={BUDGET.hidden}, batch={BUDGET.batch_size} |
| 학습 상한 | 최대 {BUDGET.epochs} epoch, 최대 {BUDGET.train_cap:,}개 정상 창 |
| 검증 조기 종료 | {BUDGET.patience} epoch 동안 개선이 없으면 중단하고 val 최소 손실 가중치를 복원 |
| 실행 | {recommendation} · {tail} |
| 집계·임계값 | 원점수, 직전 W개 점수 평균, EWMA 모두 기록 · val 정상 점수의 99백분위 |

권장 실행 방식의 각 원본 칸은 **초 / val MSE**다.

{recommendation_table}

{when_large} 상한 5천 개는 장기 시계열에서 모델들이 같은 학습 창 예산을 쓰게 하고, 합성 데이터에서 관측된 일부 손실 개선을 포기하는 선택이다. RQ별 추가 후보는 실제 계약 데이터의 val 손실을 보고 고른다.

측정 중 생성된 계약 CSV {len(contract)}개를 읽어 W=48로 정상 train·val 예측 창을 만들 수 있는지 확인했다. 로더 오류는 {contract.error.notna().sum()}건이었다. 아래 Microsoft 원본 두 개는 검증의 정상 연속 구간이 짧아 W=48 정상 창이 없었다. 이 둘은 비교 모델 전체에 W=16을 적용한다. 같은 모델에서 W=48 손실은 검증할 창이 없어 계산할 수 없다.

{short_table}

## 전체 학습 소요 추정

아래는 `N × 6 × 3 ÷ 실측 분당 완료 건수`를 분 단위로 반올림한 추정이다. 실제 원본, 이상 창 제외량, 컴퓨터 부하에 따라 달라진다. 점수 생성, 무작위 가중치 대조군, 맥락 구성 제거 비교, 지표 계산은 별도 비용이다.

{estimates}

## 구현 범위와 테스트 결과

- `src/data.py`는 계약의 `series/<series_id>.csv`를 읽는다. 정상 train 값으로 z-score를 계산한다. 예를 들어 train 평균이 10이고 표준편차가 2이면 값 14는 2다. 학습·조기 종료용 창은 각 분할 안의 정상 시점만 포함한다. 점수를 낼 때는 이전 분할에서 이미 관측한 값을 이어 쓴다.
- `src/models.py`는 비학습 기준선 4종과 학습 모델 6종을 제공한다. 달력 중앙값의 빈 요일·시각 칸은 해당 시각의 train 중앙값, 그 칸도 비었으면 train 전체 중앙값을 사용한다. 맥락 모델은 UTC 기준 시각·요일 사인/코사인, 정확히 1일·1주 전 관측값을 이용한다. lag 값과 관측 여부를 함께 넣는다. 예를 들어 전일 관측이 없으면 값 0, 마스크 0이고, 값이 실제 0이면 마스크 1이다. 학습·조기 종료용 입력에서는 이상으로 라벨된 과거 lag도 0과 마스크로 표시한다. 실제 점수를 낼 때는 당시 관측값으로 계산한다. 시각·요일만 쓰려면 `--context calendar`, 과거 값만 쓰려면 `--context lags`를 지정한다.
- 예측은 시점 t 이전 값으로 xₜ를 예측하고, 복원은 t에서 끝나는 창의 마지막 좌표를 비교한다. 각각 xₜ가 관측된 t에 제곱 오차를 기록한다. EWMA는 최근 점수에 지수적으로 더 큰 가중치를 주는 이동평균이다. 예를 들어 W=3이면 현재 점수와 직전 EWMA 가중치가 각각 0.5다.
- `src/train.py`는 시계열 × 모델 × seed 하나를 실행하고 CSV 점수와 JSON 임계값·학습 결과를 저장한다. `--untrained`는 해당 seed의 초기 가중치로 점수를 생성한다. `--metrics`는 `scripts/metrics.py`를 통해 PR-AUC, 공식 VUS-PR, Event Recall과 FPR을 계산하고 고정 임계값에 대한 Precision·Recall·F1을 추가한다. 공식 VUS-PR은 이상 이벤트 주변 허용 구간을 여러 길이로 바꾸며 계산한 정밀도·재현율 면적이다.
- pytest **{passed}개 통과**. 여섯 학습 모델 모두 작은 동일 배치의 val MSE를 0.008 미만으로 낮췄다. 미래 값 조작 전후에 이전 시점의 모델·집계 점수가 같았다. 창 경계, 맥락 결측, 복원 마지막 좌표, 조기 종료 가중치 복원, 무작위 대조군의 CSV·JSON 출력과 테스트 지표를 확인했다.

### 재실행

```sh
cd /Users/cracker/Developer/DNN/secant
.venv/bin/python -I -B scripts/bench_compute.py
.venv/bin/python -I -B scripts/bench_contract.py
.venv/bin/python -I -B -m pytest -p no:cacheprovider -o pythonpath=. -q tests | tee eda/bench_compute/pytest.log
.venv/bin/python -I -B scripts/bench_report.py
```

계약 데이터 하나의 학습과 점수 저장은 다음 명령으로 재현할 수 있다. 검증 창이 짧은
`app1-01`에서 창 16과 seed 0을 사용한다.

```sh
.venv/bin/python -I -B src/train.py data/eval/real_microsoft/series/app1-01.csv \\
  --model context_lstm --window 16 --epochs {BUDGET.epochs} --seed 0 --threads 1 --metrics \\
  --output eda/bench_compute/app1-01_context_lstm_scores.csv
```

학습 시간·손실, 작업별 처리량, 테스트 로그는 [eda/bench_compute](../eda/bench_compute/)에 있다.
"""


if __name__ == "__main__":
    (ROOT / "reports" / "compute_budget.md").write_text(report(), encoding="utf-8")
