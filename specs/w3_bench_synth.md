Task: SECANT 후보 데이터셋 조사 — 유형별 검증용 벤치마크(TAB, TSB-AD, UCR) + 인공 이상 주입 설계

먼저 /Users/cracker/Developer/DNN/secant/FRAMEWORK.md 를 읽어라. 연구 목적, RQ1~4, 선정 체크리스트, 공용 환경 규칙이 있다.

배경: 실제 운영 데이터(NAB 등)는 이상 유형 라벨이 없고 사례가 적다. RQ1~3은 "유형별" 성능 비교이므로, 유형이 구분된 평가 데이터가 필요할 수 있다.

할 일:
A. 벤치마크 조사 (실제 존재·접근 가능 여부 먼저 확인):
   - TAB (Time-series Anomaly Benchmark, decisionintelligence/TAB, 2025 전후): 수록 데이터셋, 단변량 부분, 이상 유형 정보 제공 여부, 평가 지표 구현
   - TSB-AD (TheDatumOrg/TSB-AD, NeurIPS 2024): TSB-AD-U 구성, 라벨 품질 정제 여부, VUS-PR 구현(pip 패키지 `vus` 또는 TSB-AD 내장) 사용 방법
   - UCR Anomaly Archive (Wu & Keogh): 시계열당 이상 1개, train 구간 명시 — 장단점
   - 각 벤치마크에서 Point/Collective/Contextual 유형 라벨이나 메타데이터가 있는지가 핵심.
   받을 수 있으면 단변량 부분만 data/<name>/ 에 받고 간단 통계(시계열 수, 길이, 이상 비율, 사건 수, 사건 길이 분포)만 scripts/eda_bench.py 로 계산.

B. 인공 이상 주입(통제 실험) 설계 및 프로토타입:
   - 실제 정상 시계열(NAB realAWSCloudwatch 또는 artificialNoAnomaly 처럼 공개된 것; 없으면 받은 벤치마크의 정상 구간)에 유형별 이상을 주입하는 생성기 scripts/inject.py 작성.
   - 유형 정의를 수식으로 명시: Point(global spike, 1시점, 크기 k·σ), Collective(구간 수준 이동, 형태 변화(진폭 축소/주기 소실), 노이즈 증가, 길이 L), Contextual(값은 전체 분포 안이지만 해당 시간대/위상 기준으로 이탈: 예) 야간 시간대에 주간 수준 값, 주기 위상 이동). 기존 문헌 분류(Lai et al. NeurIPS 2021 "Revisiting TSAD" 의 point-global/contextual, pattern-shapelet/seasonal/trend)와 대응시켜라.
   - 난이도 파라미터(크기, 길이)와 seed, 주입 위치(test 구간에만), 라벨 형식(시점 라벨 + 유형 라벨 + 사건 ID)을 정의.
   - 주입 결과를 유형별 예시 그림 eda/synth/figs/*.png 로 저장하고, "Contextual 주입이 실제로 전체 분포 안에 있는지"를 수치로 검증(주입 값의 전체 분포 분위수).
   - 주의: 주입 이상은 실제 이상의 대체가 아니라 유형 통제용이다. 장단점을 보고서에 쓴다.

C. 평가 도구 확인: VUS-PR, PR-AUC, Event Recall(사건 하나라도 탐지 시 1), FPR을 계산하는 작은 함수 scripts/metrics.py 를 만들고, 임의 점수로 동작을 검증(테스트 함수 포함). VUS-PR은 공식 구현을 쓰고, 설치 불가 시 사유를 기록.

산출물 (이 경로만 편집): data/<bench>/, data/synth/, scripts/eda_bench.py, scripts/inject.py, scripts/metrics.py, eda/bench/, eda/synth/, reports/eda_benchmarks_synth.md
보고서: 결론 3줄 → 벤치마크 비교표(유형 라벨 유무 핵심) → 체크리스트 7항목 점수 → 주입 설계(유형 정의 수식·파라미터 표·예시 그림) → 평가 도구 검증 결과 → 추천(실데이터와 주입 데이터를 어떻게 조합할지).

완료 증거: inject.py, metrics.py 실행 로그와 테스트 통과 결과를 보고서에 붙인다. worker_done에 결론 3줄 요약.
다른 워커가 data/nab, data/<cloud> 와 다른 보고서를 작성 중이다. 그 파일들은 건드리지 마라(NAB 정상 시계열이 필요하면 data/synth/source/ 에 직접 따로 받아라). .venv 를 재생성하지 마라.
Placement: this machine (local), the user named it.
