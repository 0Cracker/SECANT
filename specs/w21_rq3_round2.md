후속 작업 W21: RQ3 개선 루프 2차 (시도 4~8, 종료 조건까지)

규칙은 W20과 같다(hc_measure --rq 3, synth_dev2, seed 0,1,2, 학습 안 한 버전 함께, decision.tsv는 다시 읽고 끝에 붙이기, PLAN_v3 2.1 유지 판정, 메아리 보호 3.23%). 비교점은 context_lstm_calendar +0.0134다(ctx_calres_mse +0.0244는 근접 후보였지만 유지되지 않았다). 건너뛴 시도는 횟수에 넣지 않는다. 실측 8회(W20의 3회 포함)가 되거나, 학습 이득 95% CI 하한 > 0이면서 4회 이상이면 종료한다.

리드 판단 배경: ctx_calres의 학습 안 한 버전(0.5032)이 달력 기준선(0.4863)보다 높았다. RQ2와 같이 달력 표현 자체가 효과를 낸다. 이번 시도는 "그 표현 위에서 학습이 더할 수 있는 것"을 겨냥한다.

4. `ctx_calres_mse_dropmed`: ctx_calres_mse에서 중앙값을 빼지 않고 시각별 변동폭으로만 나눈 입력. 중앙값 빼기의 기여 분리(근접 후보라 실행한다).
5. `ctx_tf_mse`: ctx_transformer와 같은 구조에 MSE 손실(근접 후보 결합: MSE가 가우시안보다 나았다).
6. `ctx_ssl`: 자기지도 대조 학습(강의 8~9주차). 달력 잔차 창에 두 가지 증강(작은 잡음 σ=0.05, 진폭 0.9~1.1배)을 적용해 같은 창의 두 증강은 가깝게, 다른 창은 멀게 하는 NT-Xent 손실(온도 0.1)로 LSTM 인코더를 먼저 학습한다. 그다음 ctx_calres_mse와 같은 예측 머리를 붙여 미세 조정한다. 학습 안 한 버전은 사전학습도 미세조정도 하지 않은 것. 사전학습만 한 버전(머리만 학습)도 진단으로 함께 낸다.
7. `ctx_calres_mse_mh`: 다음 1시점 대신 다음 4시점 잔차를 함께 예측하도록 학습(다중 시점 정규화). 점수는 다음 1시점 오차.
8. `ctx_calres_mse_ens`: ctx_calres_mse를 초기값만 다르게 3개 학습해 예측 평균을 쓴다(seed s에서 s, s+100, s+200). 학습 안 한 버전도 3개 평균.

산출물: src/rq3_models.py·src/rq3_train.py 추가, tests/, results/hillclimb/rq3/, decision.tsv, reports/w20_rq3_rq1.md 끝에 "RQ3 2차" 절(시도별 표, 메아리, 종료 판정, 종료 시 RQ3 결론 초안 한 문단).
편집 범위: 위 경로. src/run.py, scripts/hc_measure.py는 등록 줄 추가만, 편집 직전에 다시 읽기. 다른 워커가 같은 시간에 RQ1 시도로 src/rq1_models.py를 만들고 같은 두 파일에 등록 줄을 추가한다.
완료 증거: pytest 전체, 시도별 JSON, 기존 JSON 해시 일치. worker_done에 시도별 학습 이득, 메아리, 판정, 종료 여부.
Placement: this machine (local), the user named it.
