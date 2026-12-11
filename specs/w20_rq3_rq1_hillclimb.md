Task W20: PLAN_v3 P2, RQ3과 RQ1 개선 루프 (예측 모델 계열)

먼저 읽어라 (상대 경로 기준 /Users/cracker/Developer/DNN/secant): reports/PLAN_v3.md (2절, 2.1절, 4절 RQ1·RQ3), reports/w16_harness.md, reports/w17_rq2_hillclimb.md (달력 잔차 계산 규칙을 재사용), reports/RESULTS.md 3·5절, src/models.py, src/train.py, src/run.py, src/rq2_models.py (달력 잔차 구현 참고), scripts/hc_measure.py, results/hillclimb/decision.tsv.

목표: RQ3 "시간 맥락을 넣으면 Contextual을 잡는가"와 RQ1 "예측 모델은 Point를 잡는가"에서, 원인 진단에 맞춘 예측 모델이 학습 없는 기준선을 넘는지 공정하게 시험한다.

리드 판단 배경: RQ2에서 달력 잔차 표현은 학습 안 한 모델에서도 효과가 났다. 그래서 이번 시도마다 학습 안 한 버전과의 차이를 특히 주의해서 본다. RQ3의 현재 기준: 달력 기준선 0.4863, 최고 학습 이득 context_lstm_calendar +0.0134. 메아리 보호 조건은 맥락 없는 LSTM의 1주 메아리 + 1%p = 3.23% 이하. RQ1 현재 기준: 이동평균 0.5026, 최고 학습 이득 context_lstm +0.0612.

규칙: hc_measure (--rq 3 또는 --rq 1), synth_dev2만, seed 0,1,2, 시도마다 학습 안 한 버전 함께, 시도 하나 = 가설 하나 = 새 모델 이름 하나, decision.tsv 기록(파일을 다시 읽고 끝에 붙인다), PLAN_v3 2.1 유지 판정. synth_eval2 열지 않는다. 입력 창은 24h(E0 선택), 은닉 32, 2층, 기존 학습 설정.

## RQ3 시도
1. `ctx_calres`: 입력 = 달력 잔차(W17 ae_calres와 같은 규칙, train에서만 계산) + 시각·요일 sin/cos. 과거 같은 시각 값(lag)은 넣지 않는다. 출력 = 다음 시점 달력 잔차의 평균과 분산(가우시안 음의 로그우도 손실). 점수 = |실제 잔차 − 예측 평균| / 예측 표준편차.
2. `ctx_calres_mse`: 1과 같지만 분산 없이 MSE, 점수 = |오차|. 1의 이득이 분산 예측에서 오는지 가르는 대조.
3. `ctx_transformer`: 1과 같은 입력·출력·손실을 작은 Transformer 인코더(2층, d_model 32, head 4, 학습형 위치 임베딩, 인과 마스크)로. 강의 Transformer 개념 적용.
4. `ctx_calres_dropmed`: 시도 1이 유지되면, 달력 중앙값을 빼지 않고 시각별 변동폭으로만 나눈 입력으로 바꿔 중앙값 빼기의 기여를 확인. 1이 유지되지 않으면 건너뛰고 기록.
시도마다 1주·1일 메아리 오탐, 정상 피크 오탐, Contextual 세부 유형별 PR-AUC를 함께 낸다.

## RQ1 시도
1. `lstm_gauss`: 원래 값 입력 LSTM이 다음 값의 평균과 분산을 예측(가우시안 음의 로그우도), 점수 = |오차| / 예측 표준편차. 정상 스파이크가 잦은 원천에서 오탐을 줄이려는 것. 원천별(특히 aws_c6585a, aws_77c1ca) 정상 오탐도 낸다.
2. `lstm_huber`: 기존 LSTM을 Huber 손실(δ=1, 표준화 단위)로.
3. RQ3 시도 1이 유지되면 그 모델을 RQ1에도 측정(새 시도로 기록).

## 산출물
src/rq3_models.py (새 파일), 필요한 학습 함수는 새 파일 또는 src/train.py 추가만, tests/, results/hillclimb/rq3/, results/hillclimb/rq1/, decision.tsv 행, reports/w20_rq3_rq1.md.
보고서: 결론 3줄 → RQ3 시도별 표(PR-AUC, 학습 이득과 CI, 학습 안 한 버전, 세부 유형별, 메아리, 판정) → RQ1 시도별 표(국소 크기별, 전역 1·2σ, 원천별 정상 오탐) → 종료 조건 판정 → 남은 문제. 완결 문장, 용어 풀이와 예시, 한국어.
편집 범위: 위 경로. src/run.py 와 scripts/hc_measure.py 는 새 모델 등록에 필요한 최소 줄만 추가한다. 다른 워커(W19)가 같은 시간에 src/rq2_models.py 를 고치고 run.py, hc_measure.py 에 등록 줄을 추가한다. 이 두 파일은 편집 직전에 다시 읽고, 등록 블록에 줄만 추가하며, 남이 추가한 줄을 지우지 않는다. 기존 모델의 출력 해시가 바뀌지 않는지 확인한다.
완료 증거: pytest, 시도별 JSON, decision.tsv 행. worker_done에 RQ3·RQ1 시도별 학습 이득, 판정, 메아리 오탐.
판단이 필요하면 ask.
Placement: this machine (local), the user named it.
