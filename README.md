# SECANT

SECANT는 서버 지표 하나의 시계열에서 값이 순간적으로 튀는 이상, 여러 시점에 걸친 이상, 평소 시간대 패턴을 벗어난 이상을 통계 기법과 딥러닝으로 비교한다.

## 최종 보고서와 후속 실험

[최종 보고서 PDF](reports/SECANT_최종보고서.pdf)와 [Word](reports/SECANT_최종보고서.docx)에 STL 잔차, 통계 두 점수, 전체 Hybrid를 같은 조건에서 비교한 결과가 있다. [후속 실험 재현 안내](followup/README.md)에서 Git에 포함된 점수로 오탐 상한 곡선, 구성요소별 결과, 입력 변경 실험의 요약과 그림을 다시 만들 수 있다. 원자료에서 점수를 다시 만드는 명령도 함께 제공한다.

## 요구 환경과 설치

실험 환경은 Python 3.11.18, macOS 27.0(arm64), Apple M5, 메모리 24 GiB였다. 학습에는 CPU를 사용하며, MPS를 쓸 수 있는 Mac에서는 일부 학습을 Apple GPU에서 실행한다. **MPS**는 PyTorch가 Apple GPU를 쓰는 기능이다. 저장된 점수로 표와 그림을 만드는 데에는 GPU가 필요 없다.

프로젝트 루트에서 아래 두 설치 방법 중 하나를 사용한다. [고정 버전 목록](requirements_draft.txt)은 실험 환경의 `pip freeze` 출력이다.

```bash
# uv
uv venv --python 3.11.18 .venv
uv pip install --python .venv/bin/python -r requirements_draft.txt
```

```bash
# pip. python3.11이 3.11.18을 가리키는 환경에서 실행한다.
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements_draft.txt
```

## 데이터 준비

배포본에 `data/eval/`과 `results/`가 들어 있으면 바로 [빠른 재현](#빠른-재현)으로 이동한다. 원본 자료부터 준비할 때는 아래 명령으로 실험에 사용한 버전을 받는다. **원천**은 이상을 주입하기 전의 실제 관측 계열 하나다. 원천에서 개발과 평가에 쓸 계열을 나눈 뒤 이상을 시험 구간에만 주입한다. 실제 라벨 자료는 운영 환경에서 탐지기가 어떻게 동작하는지 확인하는 데 쓴다.

| 자료 | 원본 위치 | 로컬 입력 |
|---|---|---|
| Numenta Anomaly Benchmark (NAB) | [고정 배포본](https://codeload.github.com/numenta/NAB/zip/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140) | `data/nab/data/`, `data/nab/labels/` |
| Microsoft Cloud Monitoring Dataset | [고정 배포본](https://codeload.github.com/microsoft/cloud-monitoring-dataset/zip/6a07a53c2fac495fb6831811df4c980d6c04bd10) | `data/microsoft_cloud/microsoft_cloud.zip` |

```bash
mkdir -p data/nab data/microsoft_cloud
curl -fL https://codeload.github.com/numenta/NAB/zip/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140 -o data/nab/nab.zip
unzip -n data/nab/nab.zip 'NAB-*/data/*' 'NAB-*/labels/*' -d data/nab
cp -R data/nab/NAB-ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/{data,labels} data/nab/
curl -fL https://codeload.github.com/microsoft/cloud-monitoring-dataset/zip/6a07a53c2fac495fb6831811df4c980d6c04bd10 -o data/microsoft_cloud/microsoft_cloud.zip
```

원본 ZIP과 함께 배포본의 `eda/`도 필요하다. `eda/nab/`와 `eda/real_eval/`에는 수작업으로 검토한 사례 기록이 있고, `eda/synth/`에는 주입 규칙을 고정한 `frozen.json` 파일이 있다. 이 파일을 둔 상태에서 자료 점검 표인 `eda/nab/files.csv`, `eda/nab/windows.csv`, `eda/microsoft_cloud/series.csv`, `eda/microsoft_cloud/events.csv`가 빠졌다면 아래 명령으로 만든다. 제출용 평가를 재현할 때는 배포본에 포함된 고정 입력을 사용한다.

```bash
.venv/bin/python -I -B scripts/eda_nab.py
.venv/bin/python -I -B scripts/eda_microsoft_cloud.py
```

평가용 데이터가 없다면 원천을 나누고 시험 이상을 주입한 뒤, 실제 라벨 평가셋을 별도로 만든다. `check_contract.py`는 시계열·사건·분할 정보의 형식과 일관성을 확인한다.

```bash
.venv/bin/python -I -B scripts/select_sources_v3.py
.venv/bin/python -I -B scripts/inject_v3.py --dataset synth_dev2 synth_eval2
.venv/bin/python -I -B scripts/build_real_eval.py
.venv/bin/python -I -B scripts/check_contract.py data/eval/synth_dev2 data/eval/synth_eval2 data/eval/real_nab data/eval/real_microsoft
```

## 빠른 재현

아래 명령은 저장된 신경망 점수를 이용한다. 표의 **PR-AUC**는 이상 시점을 점수 순위 앞에 놓을수록 높아지는 평균 정밀도다. **사건 재현율**은 이상 구간에서 한 번 이상 경보가 울린 사건의 비율이다. 평가 접근 표시인 `SECANT_OPEN_EVAL=1`은 최종 평가 데이터를 읽는 명령에만 붙인다. `stat_compare.py`는 개발 창을 고른 뒤 평가 접근을 내부에서 연다.

```bash
# 저장된 결과 파일에서 부록 B·D의 Markdown 표 출력
.venv/bin/python -I -B scripts/appendix_tables.py

# 통계 점수를 다시 계산하고 저장된 신경망 점수와 비교
.venv/bin/python -I -B scripts/stat_compare.py
SECANT_OPEN_EVAL=1 .venv/bin/python -I -B scripts/stat_compare_verify.py
SECANT_OPEN_EVAL=1 .venv/bin/python -I -B scripts/stat_breakdown.py

# 원천별 일주기·학습 길이 집계와 분석 그림
SECANT_OPEN_EVAL=1 .venv/bin/python -I -B scripts/w27_periodicity.py
```

`stat_compare_verify.py`는 별도로 구현한 통계 점수와 기존 계산이 얼마나 일치하는지 출력한다. `stat_breakdown.py`는 세부 유형별 표와 사례 그림을, `w27_periodicity.py`는 학습 이득을 원천별 일주기 강도와 학습 기간에 따라 나눈 표와 그림을 만든다. **일주기 강도**는 하루마다 반복되는 성분이 시계열의 변동을 얼마나 설명하는지 나타낸다. 보고서 그림의 생성 명령은 다음과 같다.

```bash
SECANT_OPEN_EVAL=1 .venv/bin/python -I -B scripts/report_figures.py
```

## 전체 재현

최종 평가는 한 작업 디렉터리에서 한 번만 실행하도록 되어 있다. 아래처럼 별도 작업 복사본을 만들면 제출된 최종 결과를 보존하면서 다시 학습할 수 있다. 개발 재검증은 배포본의 `results/hillclimb/`에 있는 개발 후보·결합 검증 기록과 대조한다. `results/scores/synth_dev2/` 점수가 있으면 재사용하며, 빠진 점수는 다시 학습한다. **SHA-256**은 문서와 평가 데이터가 고정한 내용과 같은지 확인하는 파일 지문이다.

```bash
# 아래는 uv를 쓰는 경우다. 설치에 pip를 쓰려면 위의 pip 방법을 적용한다.
replay_dir=$(mktemp -d)
rsync -a \
  --exclude='/.venv/' --exclude='/.pytest_cache/' \
  --exclude='/results/p3/' \
  --exclude='/results/scores/synth_eval2/' \
  --exclude='/results/scores/real_nab_v3/' \
  --exclude='/results/scores/real_microsoft_v3/' \
  ./ "$replay_dir/"
cd "$replay_dir"
uv venv --python 3.11.18 .venv
uv pip install --python .venv/bin/python -r requirements_draft.txt

# P0. 개발 기준선으로 측정 장치를 다시 검증한다.
.venv/bin/python -I -B scripts/hc_benchmark.py

# P3. 개발 재검증을 통과한 뒤 최종 합성과 실제 데이터를 평가한다.
.venv/bin/python -I -B scripts/p3_final.py --dataset synth_dev2
SECANT_OPEN_EVAL=1 .venv/bin/python -I -B scripts/p3_final.py --dataset final
```

`data/eval/`이 없는 복사본에서는 [데이터 준비](#데이터-준비)를 마친 뒤 P0와 P3를 실행한다. 최종 평가가 끝나면 [빠른 재현](#빠른-재현)의 분석 명령으로 결과를 다시 집계한다. Apple M5에서 P0 전체는 약 17분으로 추정했고, P3 개발 재검증은 저장 점수를 일부 재사용해 약 9분, 최종 평가는 약 65분이 걸렸다. 소요 시간의 근거는 [부록 A](reports/appendix_draft.md#a-재현)에 있다.

## 결과 파일 지도

| 파일 또는 폴더 | 내용 |
|---|---|
| `data/eval/` | 평가셋의 계열별 CSV, 이상 사건 표, 원천과 분할 기록 |
| `results/hillclimb/baseline/`, `results/hillclimb/decision.tsv` | P0 개발 기준선과 후보별 유지·되돌림 기록 |
| `results/p3/primary.csv`, `learning_gain.csv` | 사전등록 검정과 탐지기별 학습 이득. 후보 PR-AUC에서 같은 구조의 미학습 대조와 학습 없는 기준선 중 가장 높은 PR-AUC를 뺀다. |
| `results/p3/real_model_pr_auc.csv`, `nab_official_windows.csv` | Microsoft와 NAB의 원 라벨 평가, NAB 공식 이상 구간 분석 |
| `results/scores/` | 합성 개발·평가와 실제 자료의 모델별 저장 점수. P3 실제 점수는 `real_nab_v3/`, `real_microsoft_v3/`에 있다. |
| `results/stat_compare/pr_auc.json`, `event_recall_fpr.json`, `verify/comparison.json` | 통계·신경망 교차 비교, 경보 성능, 통계 점수 독립 검증 |
| `results/stat_compare/breakdown/`, `periodicity/`, `figures/` | 세부 유형별 PR-AUC와 사건 재현율, 원천 성질 분해, 사례 그림 |
| `reports/REPORT_ko.md`, `reports/figures/` | 초기 보고서 본문과 그림 |

## 테스트

평가 데이터 계약과 잠금, 통계 점수가 계산 시점 이후의 값을 참조하지 않는지 검사한다. 배포본의 `data/eval/`을 준비한 상태에서 실행한다.

```bash
.venv/bin/python -I -B -m pytest -p no:cacheprovider -o pythonpath=. -q tests
```
