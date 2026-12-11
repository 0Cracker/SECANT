Task W17: PLAN_v3 P2, RQ2 개선 루프 (복원 모델이 Collective를 잡도록 원리에 맞게 고치기)

먼저 읽어라 (상대 경로 기준 /Users/cracker/Developer/DNN/secant): reports/PLAN_v3.md (2절, 2.1절, 4절 RQ2), reports/w16_harness.md, reports/results_w15_dev.md, reports/RESULTS.md 4절, src/models.py, src/train.py, src/run.py, scripts/hc_measure.py, results/hillclimb/decision.tsv.

목표: RQ2 "복원 기반 모델은 Collective를 잡는가"를 공정하게 다시 시험한다. 지금 진단은 "AE는 그 시각의 기대 모양을 몰라서, 평평해진 창을 쉽게 되살려 진폭 축소를 놓친다"이다. 이 원인을 겨냥한 복원 모델을 하나씩 시험한다. 점수를 올리는 것이 목적이 아니다. 각 변경이 원인을 고치는지 측정하는 것이 목적이다.

## 규칙 (hillclimb)
- 측정은 반드시 `.venv/bin/python -I scripts/hc_measure.py --rq 2 --model <name>` (synth_dev2, seed 0,1,2). synth_eval2는 열지 않는다(SECANT_OPEN_EVAL 금지).
- 시도 하나 = 가설 하나 = 새 모델 이름 하나. 앞 시도의 변경을 쌓지 않는다. 단, 유지 판정을 받은 변경 위에서 다음 시도를 할지는 아래 순서에 적은 대로만 한다.
- 각 시도마다 학습 안 한 버전(<name>_untrained)도 hc_measure가 측정하게 한다. 학습 이득 정의는 PLAN_v3 2절이다.
- 유지 판정 (PLAN_v3 2.1): 학습 이득이 지금까지 RQ2 최고 유지값(기준선 context_lstm +0.0214)보다 +0.02 이상 높고 seed 3개 중 2개 이상에서 높을 것. 보호 조건: 정상 오탐률이 기준선 구간 통계보다 1%p 넘게 높지 않을 것. 판정과 무관하게 decision.tsv에 한 줄씩 기록(id, rq=2, hypothesis, change, before, after, delta, tests, verdict, note).
- 복원 모델이라는 성격을 지킨다. 점수는 복원 오차(또는 복원 모델 내부 표현에서 나온 값)여야 한다.
- 창 길이, 은닉 32, 2층, 학습 설정은 기존 lstm_ae와 같게 둔다(시도 5 제외). 창 길이는 E0 선택값 12h.

## 시도 순서
1. `ae_calres` 달력 잔차 LSTM-AE: 입력과 복원 대상을 "값 − 달력 기대값(학습 구간 같은 요일·시각 중앙값, 표본 3개 미만이면 시각 중앙값)"을 그 시각의 평소 변동폭으로 나눈 값으로 바꾼다. 점수는 끝점 복원 오차. 달력 통계는 train에서만 계산.
2. `ae_timecond` 시각 조건부 LSTM-AE: 원래 값 입력에 시각·요일의 sin/cos를 함께 넣고, 디코더에도 시각 정보를 넣는다. 복원 대상은 값.
3. `ae_memory` 메모리 LSTM-AE (Gong et al. 2019 MemAE 방식): 잠재 벡터를 메모리 항목(예: 50개)의 attention 가중합으로 바꾸고, hard shrinkage와 가중치 엔트로피 손실을 쓴다. 시도 1이 유지되었으면 달력 잔차 입력 위에서, 아니면 원래 값 위에서 한다. 어느 쪽인지 기록.
4. `ae_denoise` 잡음 제거 LSTM-AE: 학습 때 입력에 가우시안 잡음(표준화 값 기준 σ=0.1)을 넣고 깨끗한 창을 복원. 시도 3과 같은 기반 규칙.
5. 용량 민감도: 지금까지 유지된 최고 복원 모델을 은닉 64, 128로. 유지 판정이 아니라 민감도 보고용(decision.tsv verdict=sensitivity).

## 시도마다 함께 낼 진단
- 세부 유형별 PR-AUC(수준 이동, 진폭 축소, 분산 증가).
- 진폭 축소 사건에서 "주입 전 같은 시점보다 점수가 내려간 비율"(RESULTS.md 4절, scripts/rq2_robust.py의 방식 재사용, synth_dev2 기준). 원인을 고쳤다면 이 비율이 75%에서 크게 내려가야 한다.

## 산출물
src/ 에 새 모델 추가(기존 모델 동작 불변, 테스트 추가), scripts/ 에 필요한 보조 스크립트, results/hillclimb/rq2/<attempt>/, decision.tsv 행, reports/w17_rq2_hillclimb.md.
보고서: 결론 3줄 → 시도별 표(모델, 가설, 학습 이득과 CI, 학습 안 한 버전, 세부 유형별, 점수 하락 비율, 판정) → 유지된 모델과 이유 → 원인 진단이 맞았는지 → 남은 문제. 완결 문장, 처음 나오는 용어 풀이와 예시, 한국어.

편집 범위: src/models.py 와 src/run.py는 새 모델 등록을 위한 추가만, 새 파일 자유. scripts/hc_measure.py 는 새 모델 이름 인식에 필요한 최소 수정만(기존 출력 해시 불변을 확인). 기존 data/와 results/ 기존 파일 수정 금지. 다른 워커(W18)가 scripts/fusion_v3.py 와 results/hillclimb/rq4/ 를 동시에 작업한다. 그 파일은 건드리지 않는다.
완료 증거: pytest 통과, 시도별 hc_measure JSON, decision.tsv 행. worker_done에 시도별 학습 이득과 판정, 진폭 축소 점수 하락 비율 변화를 적는다.
판단이 필요하면 ask.
Placement: this machine (local), the user named it.
