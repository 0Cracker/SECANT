Task: 모델 구현 골격 + 학습 시간 실측 + 계산 예산 기반 설정 제안

먼저 /Users/cracker/Developer/DNN/secant/FRAMEWORK.md ("확정 사항", "데이터 계약"), reports/MODELING_guideline.md, legacy/LESSONS.md 를 읽어라. 이전 구현 legacy/code/src/ (train.py, data.py, detect.py, evaluate.py)는 참고용이다(읽기 전용).

목표: 모든 실험이 현실적인 시간 안에 끝나도록, 실제 측정한 학습 시간에 근거해 모델 설정과 실험 규모를 정한다.

1. src/ 에 최소 공통 코드를 구현한다:
   - data.py: 데이터 계약 형식 로더, train 통계로 z-score, 윈도우 생성(label=1 시점 포함 창 제외), 시점 t 정렬(점수는 x_t가 관측된 t에 기록, 미래 정보 없음).
   - models.py: 비학습(직전값, Moving Average, 달력 중앙값(요일×시각), 구간 통계), 학습(MLP 예측, Vanilla RNN, LSTM, MLP-AE, LSTM-AE, Context-aware LSTM). Context LSTM 입력: 값 + 시각 sin/cos + 요일 sin/cos + 1일 전 같은 시각 값 + 1주 전 같은 시각 값(없으면 0과 마스크). 시각·요일만/과거값만 ablation을 옵션으로.
   - 복원 모델의 점수: t에서 끝나는 과거 창의 마지막 좌표 오차.
   - scoring.py: 원점수 → {시점, 과거 W창 평균, EWMA} 3종 집계, val 정상 99백분위 임계값.
   - 평가 지표는 scripts/metrics.py 를 재사용(공식 vus).
   - train.py: 시계열 하나×모델×seed 학습, early stopping(val), 체크포인트 없이 점수 저장 가능.
2. 학습 시간 실측: 데이터가 아직 계약 형식으로 없으면 data/nab 의 nyc_taxi(30분, ~10k), ec2_cpu_utilization 파일(5분, ~4k), machine_temperature_system_failure(~22k), 그리고 1분 간격 장기 시계열 대용(길이 50k 합성 사인+잡음)으로 측정한다. 각 학습 모델에 대해 CPU vs MPS, 배치 크기, W(예: 1일 분량 vs 고정 48/96), hidden(32/64), epoch 상한, 학습 창 수 상한(예: 무작위 5천 창)을 바꿔가며 1회 학습 시간(초)과 val 손실을 표로 낸다. torch 스레드 수와 프로세스 병렬(예: 동시 4~8 프로세스) 처리량도 측정한다.
3. 예산 규칙: 모델×시계열×seed 1회 ≤ 60초(목표 20~30초). 이를 만족하면서 val 손실이 크게 나빠지지 않는 설정을 추천하라(예: 학습 창 상한, epoch 상한, 기기). 추천 설정으로 "시계열 N개 × 학습 모델 6개 × seed 3개"의 총 소요 시간을 N=10, 30, 100에 대해 추정한 표를 내라.
4. 정확성 점검: 작은 배치를 외우는지(손실 → 0 근처), 무작위 가중치 대조군 점수 생성, 점수 정렬에 미래 누수가 없는지 단위 테스트(tests/ 폴더, pytest 설치 허용).

산출물(이 경로만 편집): src/, tests/, scripts/bench_*.py, eda/bench_compute/, reports/compute_budget.md
보고서: 결론 3줄 → 실측 표 → 추천 설정 표 → 전체 실험 소요 추정 → 구현 범위와 테스트 결과.
완료 증거: pytest 통과 로그, 벤치마크 재실행 명령. worker_done에 추천 설정과 1회 학습 시간 요약.
다른 워커가 scripts/inject*.py, data/eval/* 를 작성 중이다. 건드리지 마라.
Placement: this machine (local), the user named it.
