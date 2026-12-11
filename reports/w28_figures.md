# 최종 보고서 그림 1, 2, 3, 4, 7

영어 라벨을 넣은 200 dpi PNG와 SVG를 제공한다. 그림 4는 파일명의 `6x3`을 유지하고, 보고서 표와 요청에 따라 통계 기법 4개, 딥러닝 2개, 딥러닝과 통계의 결합 1개를 모두 담았다.

## 그림 1. 고정 임계값이 놓치는 새벽 이상

[PNG](figures/fig1_fixed_threshold.png), [SVG](figures/fig1_fixed_threshold.svg)

**캡션.** 위 패널에서 낮 기준선은 보라색 마름모로 표시한 새벽 스파이크를 놓치고, 새벽 기준선은 나흘 모두 정상인 낮 관측값을 경보로 잡는다(빈 주황 원). 아래 패널은 강한 일주기 패턴을 제거한 STL 잔차 점수와 정상 검증 점수의 99백분위 경보선을 보여준다. 같은 새벽 스파이크의 잔차 점수는 경보선을 넘는다.

**계열과 선택 이유.** 평가셋의 `purchase-04__local_spike__k4__r2`에서 2018년 4월 9~12일(UTC)을 사용했다. `purchase-04`의 학습 일주기 자기상관은 약 0.87이며, 4월 10일 04:00에 삽입된 사건 2가 두 고정 기준의 문제가 동시에 드러나는 예다.

**수치 출처.** 원시값과 시각은 [계열 CSV](../data/eval/synth_eval2/series/purchase-04__local_spike__k4__r2.csv), 주입 구간은 [사건 목록](../data/eval/synth_eval2/events.csv), 주기 강도는 [원천 분리 기록](../data/eval/source_split.json)에서 읽었다. 고정 기준선은 정상 검증 원시값을 낮(10:00 이상 19:00 미만)과 새벽(00:00 이상 06:00 미만)으로 나눠 각각 99백분위를 구했다. STL은 [개발에서 선택한 2h 설정](../results/stat_compare/dev_window_choice.json)을 [기존 점수 함수](../scripts/stat_compare.py)에 전달했다. 해당 함수는 이 계열에서 직전 3시점을 사용하는 최소 창을 적용한다. STL 경보선은 [공통 임계값 함수](../src/scoring.py)로 계산했다.

## 그림 2. 원천 분리와 시험 구간 주입

[PNG](figures/fig2_data_split.png), [SVG](figures/fig2_data_split.svg)

**캡션.** 원천 20개를 개발 11개와 평가 9개로 분리하고, 평가셋은 최종 평가까지 봉인했다. 각 원천을 시간순으로 학습 60%, 정상 검증 15%, 시험 25%로 나눈 뒤 시험 구간에만 15개 세부 유형을 주입했다. 오른쪽의 NAB와 Microsoft는 실제 라벨로 강건성을 평가하는 별도 데이터이며, 이 평가에는 이상 유형 라벨을 사용하지 않았다.

**계열과 선택 이유.** 개별 계열 대신 개발셋, 평가셋, 실제 데이터 전체를 표시했다. NAB는 준비된 23원천 중 시험 라벨 사건이 있어서 P3 PR-AUC에 포함된 22원천을 표시했다.

**수치 출처.** 개발과 평가 원천 수는 [원천 분리 기록](../data/eval/source_split.json), 시계열 수와 분할 경계는 [개발 manifest](../data/eval/synth_dev2/manifest.json)와 [평가 manifest](../data/eval/synth_eval2/manifest.json), 사건 수는 [개발 사건 목록](../data/eval/synth_dev2/events.csv)과 [평가 사건 목록](../data/eval/synth_eval2/events.csv)을 읽었다. 스크립트는 분할 경계, 세부 유형별 건수, 모든 주입의 시험 구간 포함 여부를 대조한다. 실제 데이터의 원천 수는 [NAB manifest](../data/eval/real_nab/manifest.json), [NAB 사건 목록](../data/eval/real_nab/events.csv), [Microsoft manifest](../data/eval/real_microsoft/manifest.json), [Microsoft 사건 목록](../data/eval/real_microsoft/events.csv)에서 구하고 [P3 PR-AUC 집계](../results/p3/real_model_pr_auc.csv)와 대조했다.

## 그림 3. 관측값에서 경보까지

[PNG](figures/fig3_scoring_flow.png), [SVG](figures/fig3_scoring_flow.svg)

**캡션.** 예측, 복원, 통계 탐지기는 최근 관측 창과 필요한 경우 달력 특성을 받아 시점마다 오차를 내고 이상 점수를 계산한다. 점수가 탐지기별 정상 검증 점수의 99백분위 이상이면 경보가 울린다. 점선 가지의 미학습 대조군은 학습 모델과 같은 구조로 같은 점수 계산과 경보 절차를 거친다.

**계열과 선택 이유.** 공통 탐지 절차를 설명하는 도식으로, 특정 계열을 사용하지 않았다.

**수치 출처.** 99백분위는 [공통 임계값 함수](../src/scoring.py)의 경보선 규칙이다. 미학습 대조군과 시점별 점수의 사용은 [P3 평가 코드](../scripts/p3_final.py)에 근거한다.

## 그림 4. 이상 유형별 탐지기 PR-AUC

[PNG](figures/fig4_heatmap_6x3.png), [SVG](figures/fig4_heatmap_6x3.svg)

**캡션.** 평가셋 `synth_eval2`에서 탐지기별 시점 PR-AUC를 원천 단위로 평균한 값이다. 밝은 칸일수록 값이 높고, 굵은 숫자는 해당 열의 최고값이다. 가로 구분선은 위에서부터 통계 기법, 딥러닝 모델, 딥러닝과 통계의 결합을 나눈다.

**계열과 선택 이유.** 평가셋의 유형별 집계 전체를 사용했다. 집계에 포함된 원천 수는 Point와 Collective가 각각 9개, Contextual이 7개다.

**수치 출처.** [통계 비교 결과](../results/stat_compare/pr_auc.json)의 `value`를 소수 셋째 자리까지 표시하고, `sources`에서 열별 원천 수를 읽었다.

## 그림 7. 실제 장비 온도 계열에서의 최종 Hybrid 탐지기 시연

[PNG](figures/fig7_demo_series.png), [SVG](figures/fig7_demo_series.svg)

**캡션.** 맨 위는 NAB 장비 온도이고, 아래에는 최종 Hybrid 탐지기, 예측 LSTM, 달력 중앙값의 점수를 차례로 표시했다. 보라색 띠는 NAB의 공식 이상 구간이며, 각 점은 해당 탐지기의 정상 검증 99백분위 경보선 이상인 시점이다. 사건 3에서는 Hybrid와 예측 LSTM이 경보를 냈고, 사건 4에서는 세 탐지기가 모두 경보를 냈다.

**계열과 선택 이유.** NAB의 `machine_temperature_system_failure` 시험 구간에서 공식 사건 3과 4 및 앞뒤 하루를 사용했다. 한 화면 안에서 Hybrid가 사건 안팎에서 언제 경보를 내는지 두 기준 탐지기와 비교할 수 있다. 저장 점수의 시드는 0이며, 세 점수 패널은 각각의 원 단위를 대칭 로그 눈금으로 표시한다.

| 탐지기 | 사건 3 경보 시점 수 | 사건 4 경보 시점 수 | 사건 밖 정상 시점의 경보 비율 |
|---|---:|---:|---:|
| 최종 Hybrid | 22 | 514 | 233 / 3,184 (7.32%) |
| 예측 LSTM | 7 | 439 | 188 / 3,184 (5.90%) |
| 달력 중앙값 | 0 | 500 | 129 / 3,184 (4.05%) |

사건 밖 경보 비율은 그림에 표시된 시험 구간에서 NAB 공식 라벨이 정상이고 해당 탐지기의 점수가 유한한 시점을 분모로 한다. 이 구간에서 Hybrid는 두 사건 모두에서 가장 많은 시점에 경보를 냈고, 사건 밖 경보 비율도 세 탐지기 중 가장 높았다.

**수치 출처.** 관측값과 공식 사건 경계는 NAB 계열 CSV와 사건 목록에서 읽었다. Hybrid는 P3에서 저장한 `mixed__fuse_fisher/w96/seed0.parquet`을 직접 읽었고, 예측 LSTM과 달력 중앙값은 P3 로더에서 읽었다. 세 경보선 모두 P3의 검증 제외 창 설정과 `fit_thresholds`로 다시 계산했다. [계열 CSV](../data/eval/real_nab/series/machine_temperature_system_failure.csv), [사건 목록](../data/eval/real_nab/events.csv), [Hybrid 저장 점수](../results/scores/real_nab_v3/mixed__fuse_fisher/w96/seed0.parquet), [P3 점수 로더](../scripts/p3_final.py), [공통 임계값 함수](../src/scoring.py)

## 재현 및 시각 확인

초기 생성에서는 스크립트를 두 번 실행해 그림 5장의 PNG와 SVG 해시가 일치하는지 확인했다. PNG를 직접 열고 SVG를 macOS `sips`로 렌더링해 글자 겹침과 잘림도 확인했다. [생성 스크립트](../scripts/report_figures.py)

그림 1~4 초기 생성 로그 발췌.

```text
$ .venv/bin/python -B scripts/report_figures.py
Figure 1 | purchase-04__local_spike__k4__r2 | 2018-04-09 to 2018-04-13 UTC (end exclusive)
  Daytime cutoff 600.480, dawn cutoff 80.930, 4 days with false daytime alerts
  Event 2 at 2018-04-10 04:00:00+00:00: value 353.085; STL 2h setting, score 5.845, cutoff 3.074
  wrote reports/figures/fig1_fixed_threshold.png
  wrote reports/figures/fig1_fixed_threshold.svg
Figure 2 | 20 sources: 11 dev / 9 eval; 60/15/25 split; 15 injection subtypes
  {'synth_dev2': (184, 1090), 'synth_eval2': (239, 1157)}; real sources evaluated: {'real_nab': 22, 'real_microsoft': 17}
  wrote reports/figures/fig2_data_split.png
  wrote reports/figures/fig2_data_split.svg
Figure 3 | Scoring flow and normal-validation P99 cutoff
  wrote reports/figures/fig3_scoring_flow.png
  wrote reports/figures/fig3_scoring_flow.svg
Figure 4 | 7 detectors × 3 types; sources [9, 9, 7]
  wrote reports/figures/fig4_heatmap_6x3.png
  wrote reports/figures/fig4_heatmap_6x3.svg
```

그림 7 갱신은 작업 루트 `secant`에서 아래 명령으로 재현할 수 있다. 갱신된 200 dpi PNG와 SVG를 직접 확인했고, 그림 1~4의 파일 해시는 갱신 전후 일치했다.

```text
$ .venv/bin/python -B scripts/report_figures.py --figure7-only
Figure 7 | machine_temperature_system_failure | 2014-01-26 14:20 to 2014-02-10 14:05 UTC
  results/scores/real_nab_v3; seed 0; cutoffs mixed__fuse_fisher=24.9219, lstm=0.229967, calendar_median=4.21536
  Stored Hybrid scores: results/scores/real_nab_v3/mixed__fuse_fisher/w96/seed0.parquet
  Alerting points in NAB window 3: mixed__fuse_fisher=22, lstm=7, calendar_median=0
  Alerting points in NAB window 4: mixed__fuse_fisher=514, lstm=439, calendar_median=500
  Alerting points among normal observations in the excerpt: mixed__fuse_fisher=233/3184 (7.32%), lstm=188/3184 (5.90%), calendar_median=129/3184 (4.05%)
  wrote reports/figures/fig7_demo_series.png
  wrote reports/figures/fig7_demo_series.svg
```
