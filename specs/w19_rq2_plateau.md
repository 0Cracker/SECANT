Task W19: RQ2 개선 루프 2차 (정체 구간 넘기기, 시도 5~8)

먼저 읽어라 (상대 경로 기준 /Users/cracker/Developer/DNN/secant): reports/PLAN_v3.md (2절, 2.1절), reports/w17_rq2_hillclimb.md, src/rq2_models.py, src/rq2_train.py, scripts/hc_measure.py, scripts/rq2_hc_diagnose.py, results/hillclimb/decision.tsv.

배경 (리드 판단): W17의 네 시도는 모두 되돌림이었다. 그런데 패턴이 있다. 달력 잔차 입력은 진폭 축소 PR-AUC를 0.430에서 0.505로, 점수 하락률을 70.6%에서 50.7%로 바꿨다. 하지만 학습 안 한 달력 잔차 AE도 0.496이었다. 즉 개선은 "입력 표현(달력 기대값 빼기)"에서 왔고 학습에서 오지 않았다. 이번 차례는 이 전제를 직접 시험한다. 질문은 "달력 표현 위에서 학습이 더하는 것이 있는가"다.

규칙은 W17과 같다(hc_measure --rq 2, synth_dev2만, seed 0,1,2, 시도마다 학습 안 한 버전 함께, decision.tsv 기록, PLAN_v3 2.1 유지 판정, 정상 오탐 상한). 비교점은 여전히 context_lstm +0.0214다.

## 진단 (시도 아님, verdict=diagnostic)
D1. ae_calres 효과 분해: (a) 중앙값만 빼고 전역 표준편차로 나눈 버전 `ae_calcenter`, (b) 원래 값을 시각별 변동폭으로만 나눈 버전 `ae_calscale`. 학습한 것과 학습 안 한 것의 진폭 축소 PR-AUC와 RQ2 PR-AUC.
D2. 학습 없는 대응물: 달력 잔차 창에 구간 통계(평균, 표준편차, 평탄도)를 적용한 `segstat_calres`. 학습 없는 기준선 목록에 넣을지는 리드가 정한다. 이번에는 측정만 하고 decision.tsv에 diagnostic으로 남긴다. 이 값이 ae_calres 학습 버전보다 높으면 "달력 표현이면 충분하다"는 근거다.

## 시도
5. `ae_calres_tc`: 달력 잔차 입력 + 시각 조건부(두 근접 후보 결합).
6. `ae_calres_win`: ae_calres의 점수를 끝점 오차 대신 창 전체 복원 오차 평균으로.
7. `ae_calres_tc_win`: 5와 6을 결합. 5나 6 중 하나라도 유지되었을 때만 한다. 아니면 건너뛰고 그 사실을 기록.
8. `ae_calres_long`: 입력 창을 24시간(E0 상한 96시점 유지)으로 늘린 ae_calres. 하루 모양 전체를 보게 한다.

## 산출물
results/hillclimb/rq2/<attempt>/, decision.tsv 행(파일을 다시 읽고 끝에 붙인다), reports/w17_rq2_hillclimb.md 끝에 "2차 시도" 절 추가 (시도별 표 + D1·D2 진단 + RQ2 종료 조건 판정: PLAN_v3 2절의 "시도 8회 동안 유지 없음"이면 종료라고 쓰고, 그때 RQ2 결론 초안 한 문단).
편집 범위: src/rq2_models.py, src/rq2_train.py, tests/, scripts/rq2_*.py 새 파일. src/run.py 와 scripts/hc_measure.py 는 새 모델 이름 등록에 필요한 최소 줄만 추가한다. 다른 워커(W20)가 같은 시간에 src/rq3_models.py 를 만들고 run.py, hc_measure.py 에 등록 줄을 추가한다. 이 두 파일은 편집 직전에 다시 읽고, 등록 블록에 줄만 추가하며, 다른 사람이 추가한 줄을 지우지 않는다.
pytest: 평가셋 파일을 읽는 테스트 두 개도 포함해 전부 돌려라. 그 테스트가 평가셋 지문 확인만 하고 점수를 내지 않는다면 실행해도 된다. 점수를 내는 테스트라면 제외하고 이유를 적는다.
완료 증거: pytest, 시도별 JSON, 진단 JSON. worker_done에 D1·D2 수치, 시도별 학습 이득과 판정, RQ2 종료 여부.
판단이 필요하면 ask.
Placement: this machine (local), the user named it.
