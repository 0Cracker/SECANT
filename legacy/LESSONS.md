# 이전 SECANT(방향 수정 전) 참고 사항 — 참고만, 그대로 따르지 않는다

원본: legacy/report_v0.txt (보고서 텍스트), legacy/code/ (github.com/TranserZ/secant 사본)

이전 설정: NAB CPU 파일 11개 중 8개, 시간순 45/15/40 split, W=48, 파일별 모델, RevIN, val 99백분위 임계값.

새 연구에 영향을 주는 관찰:
1. test 이상 window가 8개 파일에 10개뿐 → 유형별(3유형) 비교에는 사례 수가 크게 부족할 가능성.
2. NAB window는 135~1,499 시점(11시간~5일)으로 매우 길다 → point-wise 평가에서 Point 이상과 맞지 않을 수 있음.
3. 점수 집계 혼동: LSTM-AE(윈도우 평균 오차)의 우위는 학습 전(무작위 가중치)에도 존재 (0.388 vs 0.271). LSTM 오차에 EWMA를 적용하면 0.306→0.522. 즉 "복원 vs 예측" 비교는 점수 집계 방식(시점/윈도우/평활)을 통제해야 한다.
4. 수준 이동이 유지되는 파일(rds cc0c53, e47b3b, ec2 ac20cd): 고정 임계값에서 test의 ~67%를 이상으로 판정.
5. ec2_cpu_utilization_fe7f93의 이상 window는 어떤 모델도 못 찾음, 육안으로도 구별 안 됨 → 라벨 신뢰성 문제.
6. UCR 사전학습, global model은 이제 범위 밖(후속 연구).

재사용 가능한 코드:
- legacy/code/src/vus.py: VUS-PR 공식 코드 이식본 (원본과 결과 일치 확인됨)
- legacy/code/scripts/download_nab.py: NAB 고정 버전 다운로드
- legacy/code/scripts/download_ucr.py, src/ucr.py: UCR 아카이브 로더
- legacy/code/src/data.py, detect.py, evaluate.py: split·윈도우·임계값·구간 F1
