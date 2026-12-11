Task: 실험 러너 + 공통 평가 스크립트 + E0 점검(W 선택 포함)

먼저 읽어라 (모든 상대 경로는 /Users/cracker/Developer/DNN/secant 기준):
- FRAMEWORK.md, reports/PLAN.md (전체. 특히 0절, 4절 공통 규칙, 4.4절 이상 직후 점수, 6절 결과 표, 7절 E0)
- reports/val_rule_and_w.md, reports/compute_budget.md
- src/ 전체, scripts/metrics.py, scripts/check_windows.py, tests/

목표: PLAN.md의 실험을 설정 파일 하나로 재현 가능하게 돌리는 러너와 평가 스크립트를 만들고, E0 점검을 실행한다. E1~E3 본 실행과 synth_eval 평가는 하지 않는다 (synth_eval 점수를 계산하거나 열어보지 마라. 메인이 E0 결과를 검증한 뒤 따로 지시한다).

1. 러너 src/run.py + configs/*.yaml
   - 입력: 데이터셋 목록, 모델 목록(기준선 4종, 학습 모델 6종: mlp, rnn, lstm, mlp_ae, lstm_ae, context_lstm 및 context 변형 calendar/lags), seed 목록, W 후보(시간 단위: 2h, 12h, 24h, 간격별 시점 수로 변환, 상한 96), 무작위 가중치 대조군 여부, 장치 배정.
   - 학습 단위: manifest의 fit_group(주입 데이터)마다 한 번 학습하고, 그 그룹의 모든 시계열을 점수화한다. real_* 는 시계열마다 하나의 그룹. 그룹 안 시계열들의 train/val이 바이트 단위로 같은지 확인하고 다르면 실패시켜라.
   - 원점수(raw)만 저장: results/scores/<dataset>/<model>/w<W>/seed<k>.parquet (열: series_id, timestamp, raw, 그리고 학습 메타데이터는 같은 이름 .json: best_epoch, 학습/val 창 수, 소요 초, 장치). 집계·임계값·지표는 저장하지 않는다(평가 스크립트에서 계산).
   - 병렬: compute_budget.md 추천 (CPU 3 + MPS 1 등)으로 프로세스 병렬. 이미 결과 파일이 있으면 건너뛰기(재시작 가능). 실패한 작업은 로그에 원인과 함께 남기고 나머지는 계속.
   - 1회 학습 60초 초과 시 기록.
2. 평가 스크립트 scripts/evaluate.py (점수 → 표)
   - 집계 3종: 시점, 과거 W창 평균, EWMA(span=W). W는 그 모델의 W.
   - 임계값 (PLAN 4.2): val 정상 점수 99백분위. val 이상 직후 구간(이상이 끝난 뒤 W 후보 최댓값만큼의 시점: 60분 24, 30분 48, 1분·5분 96) 제외. 남은 정상 시점이 50개 미만이면 그 시계열은 임계값 지표에서 제외 표시.
   - 지표: PR-AUC, VUS-PR(scripts/metrics.py의 공식 vus), 직후 제외 PR-AUC, Precision/Recall/F1, Event Recall, 구간별 FPR (이상 직후 구간 / 1일·1주 뒤 같은 시각 ±2시간 메아리 구간 / 그 밖). 정의는 PLAN 4.4.
   - 유형별 집계: anomaly_type과 subtype 별로. 한 시계열에 여러 유형이 있으면 다른 유형의 사건 시점은 해당 유형 평가에서 제외(정상으로 세지 않음)하는 방식과, 포함하는 방식 중 어느 쪽을 썼는지 명시. 추천: 제외.
   - 신뢰구간: 주입 데이터는 원천(source) 단위, 실제 데이터는 시계열 단위 부트스트랩 95% (1000회).
   - 사건 × 모델 탐지 행렬(고정 임계값 기준) 저장: E4용.
   - 사건 기준 점수 곡선: 이상 끝 시점을 0으로 맞추고 val 정상 점수 중앙값으로 나눈 점수의 모델별 중앙값, offset -10..+2W_max.
   - 출력: results/tables/<experiment>/*.csv, results/curves/.
   - scoring.fit_thresholds 를 위 규칙으로 고치고 tests/ 에 테스트 추가 (직후 구간 제외, 50개 미만 표시).
3. E0 점검 (synth_dev만, real_* 는 아래 4번 항목만)
   | 점검 | 통과 조건 |
   | 미래 누수 | 기존 테스트 + 러너 경로 전체에서 t 이후 값을 바꿔도 t까지 점수 불변 (통합 테스트) |
   | 기준선 재현 | 달력·이동평균 기준선의 synth_dev 결과가 eda_injection_v2 관문 표와 같은 방향 (정확히 같은 계산이 아니면 차이 원인 설명) |
   | 학습 효과 | 각 학습 모델의 val 손실 < 무작위 가중치 val 손실, 모든 fit group에서 |
   | 시간 | 1회 학습 최대 60초 미만 (W=96 포함) |
   | app1-05 학습 곡선 | real_microsoft app1-05 (그리고 val 이상이 있는 Microsoft 8개 계열)에서 학습 모델 6종 × W 3후보의 best_epoch와 학습 곡선. 1~3 epoch에서 멈추는 비율을 보고. 멈추면 "최소 5 epoch" 규칙 적용 전후를 비교해 추천 |
   | W 선택 | 학습 모델마다 W 후보 3개 × seed 0,1,2를 synth_dev에서 돌린다. 선택 지표(사전 고정): Point, 수준 이동, 진폭 축소, Contextual 네 유형 PR-AUC의 평균(매크로), 세 집계 방식의 평균. 가장 높은 후보를 고른다. 차이가 seed 표준편차보다 작으면 그 사실을 적고 더 짧은 W를 고른다(계산 비용). 표 전체를 보고 |
   | 이상 직후 점수 | synth_dev에서 모델별 회복 시간 중앙값과 Context LSTM 메아리 경보 비율. 메인의 예비 측정(nyc_taxi, LSTM 2칸, Context LSTM 1주 메아리 0.78)과 같은 방향인지 |
4. 결과 보고: reports/e0_check.md. 결론 3줄 → 점검 표(통과/실패/원인) → W 선택 표 → 학습 곡선 → 이상 직후 → 남은 문제와 E1~E3 실행 추정 시간(실측 기반).

문체: 사람이 바로 읽고 이해하게 쓴다. 완결된 문장, 처음 나오는 용어는 뜻과 작은 예시, 규칙마다 이유와 수치. 메모체 금지. 한국어.

편집 범위: src/, tests/, configs/, scripts/evaluate.py, results/, reports/e0_check.md. data/ 는 읽기만. 다른 보고서는 건드리지 마라 (PLAN.md는 메인이 고친다).
판단이 필요한데 PLAN에 답이 없으면 ask로 물어라. 실패한 점검은 숨기지 말고 원인과 함께 보고하라.
완료 증거: pytest 전체 통과 로그, E0 실행 명령과 재실행 시 결과 파일 해시 일치(결정적이지 않은 부분은 이유와 함께), results/tables/e0/ 파일 목록. worker_done에 점검 통과 여부, 모델별 선택 W, E1~E3 실행 추정 시간 요약.
Placement: this machine (local), the user named it.
