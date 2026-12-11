Task: 인공 주입 v2 — 정상 원천 확대, EDA, dev/eval seed 분리, 유형 타당성 관문 재검증

먼저 /Users/cracker/Developer/DNN/secant/FRAMEWORK.md (특히 "확정 사항"과 "데이터 계약")와 reports/INJECTION_rationale.md, reports/eda_benchmarks_synth.md 를 읽어라. 기존 scripts/inject.py 를 확장한다.

목표: RQ1~3 정량 평가의 주 데이터인 주입 평가셋을 확정한다.

1. 정상 원천 선정 + EDA (원천당 그림과 표):
   - 기존: NAB nyc_taxi(실제), art_daily_small_noise(구현 점검용, 주 결과 집계에서는 제외).
   - 추가: Microsoft Cloud Monitoring(data/microsoft_cloud, eda/microsoft_cloud/series.csv 참고)에서 일주기가 뚜렷하고 원 라벨 없는 연속 정상 블록이 충분한 서비스 지표 2~3개, NAB realAWSCloudwatch(data/nab)에서 이상 구간과 떨어진 정상 블록 1~2개(주기 약함·정상 스파이크 있는 유형 대표).
   - 선정 기준: 원 라벨 없는 연속 구간, 결측 2시점 이하(보간 규칙 기록), train 60%가 7일 이상. 기준을 못 맞추면 완화 내용과 이유를 기록.
   - 원천별 EDA: 길이·간격, 일/주 ACF, STL 계절성 강도, 변동성, 정상 스파이크 빈도, 요일·시각 셀별 train 표본 수. 이 원천들이 서로 다른 특성(주기 강/약, 간격 차이)을 대표한다는 것을 표로 보여라.
   - 원천 간격이 1분처럼 짧고 길이가 매우 길면, 계산 예산을 위해 5분 등으로 리샘플(평균)하거나 길이를 자르는 것을 허용한다. 그 결정과 이유를 기록.
2. Contextual 주입은 요일 맥락이 필요하다. 원천에 주 주기가 약하면 시각 맥락(피크 소실/피크 이동) 위주로 쓰고, 어떤 세부 유형이 어느 원천에서 가능했는지 표로 남겨라.
3. seed 분리: dev seed 집합(파라미터 조정용)과 eval seed 집합(최종 평가용, 조정 후 1회 생성)을 분리한다. eval 셋에서 실제 원천(art_daily 제외) 합계로 Point ≥60, Contextual ≥60, Collective 세부 유형별 ≥30 사건. 혼합 주입(한 시계열에 여러 유형, RQ4용) 셋을 별도로 만든다.
4. 유형 타당성 관문: 학습 없는 탐지기(직전값 차분, 이동평균 잔차, 달력 중앙값 잔차, 구간 통계)를 dev 셋에서 원천별로 실행해 통과 여부를 표로 낸다. 조정은 dev에서만. 최종 eval 셋에서도 같은 표를 한 번 계산해 보고(조정에 쓰지 않음).
5. 출력은 데이터 계약 형식으로: data/eval/synth_dev/, data/eval/synth_eval/, data/eval/synth_mixed/. 사례(case)는 계약의 series_id 하나에 대응.
6. 계산 예산: 주입 평가셋 전체 시계열 수와 총 train 시점 수를 보고하라. 모델 1개×seed 1개로 전체 셋을 도는 학습량이 너무 커지지 않도록, 사례 수는 "같은 정상 원천의 test 구간에 여러 사건을 배치"하는 방식으로 사건 수를 늘리고 시계열 수는 늘리지 않는 방향을 우선 검토해라(train은 원천당 한 번만 학습하면 되도록). 이 설계(원천당 학습 1회, test 변형 여러 개)가 가능한지 판단하고 채택 여부를 기록.

산출물(이 경로만 편집): scripts/inject.py(및 scripts/inject_*.py), data/eval/synth_*, data/synth/, eda/synth/, eda/sources/, reports/eda_injection_v2.md
보고서: 결론 3줄 → 원천 EDA 표 → 세부 유형×원천 가능 표 → eval 사건 수 표 → 타당성 관문 표(dev/eval) → 계산량 요약 → 한계.
완료 증거: inject 스크립트 PASS 로그, 데이터 계약 검사(열·값 범위·train/val 무주입) PASS. worker_done에 결론과 eval 사건 수 요약.
다른 워커가 src/ (모델 코드)와 data/eval/real_* (실제 데이터)를 작성 중이다. 건드리지 마라.
Placement: this machine (local), the user named it.
