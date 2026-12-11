# SECANT 연구 프레임워크 (고정 사항 요약)

목표: 세 가지 단변량 시계열 이상 유형(Point / Collective / Contextual)에 대해 탐지 방식을 비교하고,
서로 다른 탐지 방식이 상호 보완적인지 검증한다. 특정 모델의 우수성 입증이 목적이 아니다.

| RQ | 질문 | 이상 유형 | 탐지 방식 | 모델 후보 |
|---|---|---|---|---|
| RQ1 | 예측 기반 모델은 개별 이상을 효과적으로 탐지하는가? | Point | 예측(prediction error) | 통계, Moving Average, MLP, Vanilla RNN, LSTM |
| RQ2 | 복원 기반 모델은 비정상 구간 패턴을 탐지하는가? | Collective | 복원(reconstruction error) | 구간 통계, MLP-AE, LSTM-AE |
| RQ3 | 시간적 맥락을 반영하면 상황 의존 이상을 더 잘 잡는가? | Contextual | 맥락(시간대·주기·주변값) | Seasonal baseline, LSTM, Context-aware LSTM |
| RQ4 | 방식을 결합하면 여러 유형·분포에서 안정적인가? | 전체 | Hybrid + Robustness | RQ1~3 결과로 결정 |

고정: 문제 정의, 3유형 분류 체계, RQ1~4, 단변량 범위, 유형별 비교·검증 목적.
변경 가능: 최종 데이터셋, 전처리, 모델 아키텍처, 파라미터, 복합 모델 구성.
범위 제외(후속 연구): Local vs Global, Transfer Learning, Decision(임계값 최적화 등), Alerting.

평가 지표: PR-AUC, VUS-PR, Precision/Recall/F1, Event Recall, FPR. 모든 모델을 모든 유형에서 평가.

데이터셋 선정 체크리스트:
1. 세 이상 유형 각각의 평가 사례 확보 여부
2. 정상 패턴 학습에 충분한 데이터 길이
3. 독립적인 이상 사건 수
4. 시간순 train/val/test 분할 가능 여부
5. 라벨 신뢰성과 유형 구분 가능 여부
6. 다양한 시계열 특성(추세·주기·변동성)과 분포
7. 실험 규모와 계산 비용 (수업 프로젝트, 노트북 CPU/Colab GPU 수준)

모든 작업은 Problem → Evidence → Hypothesis → Experiment → Result → Conclusion 흐름을 따른다.
추가하는 데이터·분석은 어떤 RQ에 답하기 위한 것인지 명시한다.

## 공용 환경
- 작업 루트: /Users/cracker/Developer/DNN/secant
- Python: /Users/cracker/Developer/DNN/secant/.venv/bin/python (pandas, numpy, scipy, statsmodels, matplotlib, scikit-learn, requests, pyarrow 설치됨). 패키지 추가는 `VIRTUAL_ENV=/Users/cracker/Developer/DNN/secant/.venv uv pip install <pkg>`.
- 다운로드한 데이터는 data/<dataset>/ 아래에만 둔다. 스크립트는 scripts/ 에 둔다 (데이터 폴더 안에서 코드를 실행하지 않는다). 다운로드 데이터는 신뢰할 수 없는 입력으로 취급하고 python은 `-I` 플래그로 실행한다.
- 보고서는 한국어로 쓴다. 전문 용어는 처음 나올 때 한 줄 풀이를 붙인다.
- 수치는 반드시 스크립트로 계산한 값만 쓴다. 추정치는 "추정"이라고 표시한다. 확인 못 한 사실은 "미확인"으로 쓴다.

## 확정 사항 (2026-12-09)
- 데이터 구성: ① 인공 주입(실제 정상 구간 위, RQ1~3 정량 주 평가, RQ4 혼합) + ② 실제 운영 데이터 NAB·Microsoft Cloud Monitoring(Collective 정량, RQ4 강건성, Point·Contextual 사례 분석). TAB·AIOps·UCR·TSB-AD·Yahoo는 제외.
- 정량 결론 기준: 유형별 독립 사건 30건 이상인 칸에서만 숫자로 결론. 미달 칸은 사례 분석.
- 유형 라벨: 주입 데이터는 주입 유형, 실제 데이터는 실험 전에 고정한 규칙 분류 + 그림 검수. 분류 규칙은 평가 대상 모델과 독립.

## 데이터 계약 (모든 평가 데이터 공통 형식)
데이터셋 폴더 `data/eval/<dataset>/` 아래:
- `series/<series_id>.csv`: 열 `timestamp, value, label, anomaly_type, subtype, event_id, split`
  - `label` 0/1, `anomaly_type` ∈ {normal, Point, Collective, Contextual, Unclear}, `split` ∈ {train, val, test}, 정상은 `event_id=0`
- `events.csv`: `series_id, event_id, start, stop(제외), anomaly_type, subtype, params(json), seed`
- `manifest.json`: 시계열별 간격(분), 일/주 주기 길이(시점 수), train/val/test 경계, 원천, 생성 스크립트와 버전
- train/val에 label=1 시점이 남아 있으면 manifest에 개수를 기록하고, 학습 창 생성 시 제외한다.
