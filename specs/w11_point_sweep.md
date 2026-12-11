Task: Point 크기 스윕 평가셋 만들기 + 점수화 (RQ1 보강)

먼저 읽어라 (상대 경로는 /Users/cracker/Developer/DNN/secant 기준): FRAMEWORK.md, reports/PLAN.md (E1), reports/results_e1_e3_raw.md (E1 절), reports/eda_injection_v2.md, scripts/inject_v2.py, src/run.py, configs/e1.yaml.

## 문제 (메인 검증)
synth_eval의 Point 108건은 모두 강도 5σ(학습 99백분위 위로 5σ)였다. 그래서 학습 모델, 무작위 가중치 모델, 이동평균, 직전값이 모두 108/108을 잡았다. Point PR-AUC는 LSTM 0.8901, 이동평균 0.8905로 차이가 0.0004이고, 학습 − 무작위 차이도 0이다. 천장 효과라서 RQ1("예측 기반이 개별 이상을 효과적으로 탐지하는가", "어디부터 놓치는가")에 답할 수 없다. PLAN의 2.5σ/4σ/6σ 크기별 분석도 데이터가 없어 하지 못했다.

## 할 일
1. 새 평가셋 data/eval/synth_point/ (데이터 계약 형식). 원천은 synth_eval과 같은 6개 실제 원천, train/val은 synth_eval과 바이트 단위로 같게 (fit_group 공유, manifest에 기록). test 구간에만 주입.
   - 두 세부 유형:
     a. global_spike: 기존 정의(학습 99백분위 기준) 강도 k ∈ {1, 2, 3, 4, 5}σ.
     b. local_spike: 값은 학습 정상 범위(1~99백분위) 안에 두고, 직전 2시간 이동평균에서 k·σ_local 만큼 벗어나는 한 시점. σ_local은 학습 구간 "직전 2시간 이동평균 잔차"의 강건 표준편차(MAD×1.4826). k ∈ {2, 3, 4, 6}. 범위 안에 못 넣는 위치는 건너뛰고 기록.
   - 크기별로 원천당 최소 6건, 실제 원천 합계 크기별 30건 이상 목표. 한 시계열에 한 크기·한 세부 유형만 넣고 사건 간 최소 간격은 하루(메아리 구간과 겹치지 않게 1주 같은 시각은 피한다).
   - seed: 기존 dev/eval/mixed seed와 겹치지 않는 새 seed 집합. 생성 전에 seed와 파라미터를 고정 파일로 남겨라. 생성 후 파라미터를 바꾸지 않는다.
   - 유형 타당성 관문: 기존 Point 관문(이동평균 잔차)을 크기별로 계산해 표로만 보고한다. 작은 크기에서 관문을 못 넘는 것은 예상된 결과이므로 사건을 빼지 않는다(크기별 탐지 곡선이 목적).
   - 계약 검사 scripts/check_contract.py PASS.
2. 점수화: configs/e1_point.yaml 로 E1 모델(직전값, 이동평균, 구간 통계, 달력, mlp 24h, rnn 12h, lstm 24h, 각 무작위 대조군)과 lstm_ae 12h, context_lstm 24h 를 seed 0,1,2로. 같은 fit_group·seed·W 는 E1~E3 원점수 생성과 같은 학습이어야 한다: 재학습 결과의 val 손실·best_epoch가 E1~E3 기록과 일치하는지 확인하라(결정성).
3. 평가: 기존 scripts/evaluate.py 로 results/tables/e1_point/. evaluate.py 수정이 필요하면 최소한으로 하고 테스트를 추가하라. 다른 워커가 같은 시기에 evaluate.py 로 E4 분석을 하므로, 기존 출력이 바뀌지 않음을 해시로 확인하라.
   - 핵심 출력: 세부 유형 × 크기별 PR-AUC와 사건 재현율(고정 임계값), 모델별 곡선 그림(x=크기, y=사건 재현율, 무작위 대조군 점선). 학습 − 무작위, LSTM − 이동평균 짝 비교 [95% CI].
4. 보고서 reports/results_e1_point.md: 실행 요약 3줄, 생성 규칙 표, 관문 표, 크기별 결과 표와 그림, 이상해 보이는 값 목록. 해석 문장(가설 판정)은 쓰지 마라. 메인이 쓴다.

문체: 완결 문장, 처음 나오는 용어 풀이와 예시, 규칙마다 이유와 수치. 한국어.
편집 범위: scripts/inject_point.py (새로), data/eval/synth_point/, configs/e1_point.yaml, results/scores/synth_point/, results/tables/e1_point/, results/curves/ (e1_point_ 접두사), eda/synth/point_sweep/, reports/results_e1_point.md. scripts/evaluate.py는 위 조건에서만.
판단이 필요하면 ask. 완료 증거: 계약 검사 PASS, 결정성 확인 로그, pytest 통과, 평가 재실행 해시 일치. worker_done에 크기별 사건 수와 핵심 표 요약.
Placement: this machine (local), the user named it.
