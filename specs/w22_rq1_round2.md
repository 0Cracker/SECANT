후속 작업 W22: RQ1 개선 루프 2차 (시도 3~8, 종료 조건까지)

먼저 읽어라 (상대 경로 기준 /Users/cracker/Developer/DNN/secant): reports/PLAN_v3.md (2절, 2.1, 2.2), reports/w20_rq3_rq1.md (RQ1 절), src/rq3_models.py, src/rq3_train.py, scripts/hc_measure.py, results/hillclimb/decision.tsv.

규칙: hc_measure --rq 1, synth_dev2만, seed 0,1,2, 학습 안 한 버전 함께, decision.tsv는 다시 읽고 끝에 붙이기, PLAN_v3 2.1 유지 판정. 비교점은 context_lstm +0.0612. 건너뛴 시도는 횟수에 넣지 않는다. 실측 8회(W20의 2회 포함) 또는 학습 이득 95% CI 하한 > 0이면서 4회 이상이면 종료. 시도마다 국소 크기별(2,3,4,6)·전역 1·2σ PR-AUC와 원천별 정상 오탐(특히 aws_77c1ca, aws_c6585a, outbound-22)을 함께 낸다.

리드 판단 배경: 가우시안 출력은 전체 정상 오탐을 4.97%에서 3.42%로 줄였지만 학습 이득은 +0.0343이었다. 현재 최고는 맥락 입력을 받는 context_lstm이다. 근접 후보를 결합하고, 정상 스파이크의 두꺼운 꼬리를 직접 다루는 쪽을 시험한다.

3. `ctx_lstm_gauss`: context_lstm 입력(시각·요일, 1일·1주 전 값) + 가우시안 평균·분산 출력, 점수 = |오차| / 예측 표준편차.
4. `ctx_lstm_cal_gauss`: context_lstm_calendar 입력(시각·요일만, 메아리 방지) + 가우시안 출력.
5. `lstm_student`: 원래 값 LSTM + Student-t 음의 로그우도(자유도도 학습, 하한 2.1), 점수 = 표준화 오차의 −log 밀도. 정상 스파이크가 잦은 원천의 두꺼운 꼬리를 모델에 넣는 것.
6. `ctx_calres_mse_rq1`: W20의 ctx_calres_mse를 RQ1에서 측정(이미 구현됨, 새 학습 불필요하면 저장 점수 재사용 가능 여부 확인).
7. `ctx_lstm_ens`: context_lstm을 초기값만 다르게 3개 학습(seed s, s+100, s+200)해 예측 평균, 점수 = |평균 예측 오차|. 학습 안 한 버전도 3개 평균.
8. 3~7 중 학습 이득이 가장 높은 두 후보의 결합 하나(근접 후보 결합). 무엇을 왜 결합했는지 note에 적는다.

산출물: src/rq1_models.py(새 파일, rq3 코드 재사용은 import로), tests/, results/hillclimb/rq1/, decision.tsv, reports/w22_rq1.md (결론 3줄 → 시도별 표 → 원천별 오탐 → 종료 판정 → 종료 시 RQ1 결론 초안). 완결 문장, 용어 풀이, 한국어.
편집 범위: 위 경로. src/run.py, scripts/hc_measure.py 는 등록 줄 추가만, 편집 직전에 다시 읽기. 다른 워커가 같은 시간에 src/rq3_models.py 를 고치고 같은 두 파일에 등록 줄을 추가한다. src/rq3_models.py 는 import만 하고 수정하지 않는다.
완료 증거: pytest 전체, 시도별 JSON, 기존 JSON 해시 일치. worker_done에 시도별 학습 이득과 판정, 종료 여부.
Placement: this machine (local), the user named it.
