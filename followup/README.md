# SECANT 후속 실험 재현

[최종 보고서](../reports/SECANT_최종보고서.pdf) 6.2절과 7장에서 사용한 분석이다. 같은 지표에서 STL과 Hybrid를 비교하고, 구간 통계와 달력 중앙값을 고정한 채 LSTM을 더한 차이도 따로 계산한다. 12개 주 비교의 판정 기준은 최종 평가 전에 고정했다. 오탐 상한, 구성요소, LSTM 입력 변경, 실제 자료의 추가 대조군은 최종 평가 후 분석했다.

보고서 부록 A에서 언급한 `SECANT_analysis.zip`의 곡선과 순차 추가 분석은 이 폴더의 `analyze.py`에, `SECANT_review_experiments.zip`의 대조 실험은 나머지 스크립트에 통합했다.

## Git에 포함된 입력으로 재현

아래 명령은 **저장소 루트**에서 실행한다. Python 3.11 환경과 이 폴더의 네 패키지를 사용한다. 저장소 전체의 실험 환경을 이미 설치했다면 마지막 명령만 실행한다.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r followup/requirements.txt
.venv/bin/python -B followup/reproduce.py /tmp/secant-followup-results
```

명령은 출력 폴더에 CSV와 그림 2개를 만들고, CSV를 [보고서 기준 결과](results/)와 수치로 대조한다. 그림 파일은 글꼴이나 렌더러에 따라 바이트가 달라질 수 있다. 원본 클라우드 데이터, 개인 Downloads 폴더, 외부 분석 ZIP, GPU가 필요 없다.

| 보고서에서 확인할 것 | 재현 결과 |
|---|---|
| 6.2.1절의 일곱 오탐 상한과 기본 경보선 | `curve.csv`, `curve_by_source.csv`, `matched_fpr.png` |
| 7.3절의 통계 → 예측 LSTM 추가 → 달력 LSTM 추가 | `ablation.csv`, `ablation_by_source.csv` |
| 7.2절의 시험 정상 상한과 검증 기간에서 고정한 경보선 | `summary.csv`, `by_source.csv` |
| 7.3절의 학습한 두 LSTM만 사용한 대조군, 초기 가중치 대조군, 유형별 STL 비교 | `subtypes.csv`, `paired.csv` |
| 6.2.2절의 시각 변경, 최근 값 역순, 전날·전주 값 제거 | `probe*_summary.csv`, `probe*_by_source.csv`, `probe_contrasts.csv`, `sensitivity_and_subtypes.png` |

[inputs/scores.npz](inputs/scores.npz)는 원본 지표에서 만든 시험 파일 203개 × 시드 3개의 시험 점수, 라벨, 사건 범위, 관측 간격과 검증 경보선을 담는다. 모델 이름과 열 순서는 `models`, 파일과 시드의 대응 관계는 `index`에 저장했다. 각 모델의 5% 검증 경보선은 유효한 정상 검증 점수에서, 99백분위 기본 경보선은 본실험의 검증 규칙으로 계산했다. `probe_cases.csv`와 `probe_untrained_cases.csv`는 입력 변경 실험의 **시험 파일·시드·조건별 AP와 정상 예측오차**다. 빠른 명령은 이 값들을 다시 집계한다. 가중치 학습과 개별 예측까지 다시 계산하는 절차는 아래에 있다.

`test_normal_5pct`는 각 시험 파일의 정상 시점 중 최대 5%에서 경보를 허용하는 **모델 비교 조건**이다. `validation_5pct`는 과거 검증 기간에서 같은 규칙으로 경보선을 정한 뒤 시험한다. `curve.csv`에서 `budget=-1`은 정상 검증 점수의 99백분위다. 비율은 0~1로 저장한다. 같은 원본 안에서 설정과 시드를 평균한 뒤 서로 다른 원본 지표에 같은 비중을 준다. `paired.csv`는 원본을 짝지어 10,000번 다시 뽑은 보정 전 95% 구간이다.

`STL`은 STL 잔차, `Stats`는 구간 통계와 달력 중앙값, `Learned pair`는 예측 LSTM과 달력 LSTM, `Hybrid`는 네 점수의 Fisher 결합이다. `Statistical trio`는 별도의 통계 3종 결합이다. 예를 들어 `summary.csv`에서 `Collective / test_normal_5pct`의 사건 재현율은 STL 59.0%, Stats 66.5%, Learned pair 70.1%, Hybrid 75.3%다.

## 원자료와 모델에서 다시 계산

1. [루트 README](../README.md)의 **데이터 준비 → 전체 재현 → 빠른 재현** 절차를 따른다. 외부 원본에서 만든 `data/eval/`, P3의 `results/scores/{synth_eval2,real_nab_v3,real_microsoft_v3}/`, `results/p3/primary.json`, 개발에서 정한 `results/stat_compare/dev_window_choice.json`이 있어야 한다. 본실험용 전체 환경은 [requirements_draft.txt](../requirements_draft.txt)를 사용한다.
2. 그 작업 복사본의 루트에서 아래 명령을 실행한다. 새 입력과 출력은 별도 경로에 쓴다.

```sh
work=$(mktemp -d)
SECANT_OPEN_EVAL=1 .venv/bin/python -B followup/export_scores.py . "$work/inputs/scores.npz"
SECANT_OPEN_EVAL=1 .venv/bin/python -B followup/probe_inputs.py . "$work/inputs"
SECANT_OPEN_EVAL=1 .venv/bin/python -B followup/probe_inputs.py . "$work/inputs" --untrained
.venv/bin/python -B followup/reproduce.py "$work/tables" --inputs "$work/inputs"
SECANT_OPEN_EVAL=1 .venv/bin/python -B followup/check_primary.py . "$work/tables"
```

`export_scores.py`는 학습한 모델과 초기 가중치 대조군 점수를 읽고 통계 점수와 여러 조합을 다시 계산한다. 네 점수를 합친 값은 본실험이 저장한 Hybrid 점수와 대조한다. `probe_inputs.py`는 S1의 맥락 LSTM을 같은 구조와 시드로 다시 만들고, 원래 입력의 검증·시험 점수를 저장 점수와 비교한 뒤 입력을 하나씩 바꾼다. 재학습 일치 기준은 절대 오차 1e-6, 상대 오차 1e-5다. 다른 연산 장치나 라이브러리에서는 부동소수점 차이가 날 수 있다.

마지막 명령은 원래 점수에서 12개 사전 비교를 다시 계산해 표본 수, 차이, 신뢰구간, Holm 보정 판정까지 원본 JSON과 대조한다. 실제 Microsoft 17개 및 NAB 22개 지표에서의 추가 대조도 계산한다. 이 두 결과는 [primary_replay.csv](results/primary_replay.csv)와 [real_controls.csv](results/real_controls.csv)에 있다. 전체 P3 점수를 읽는 이 단계는 위의 빠른 명령과 별도다.
