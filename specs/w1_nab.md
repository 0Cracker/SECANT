Task: SECANT 후보 데이터셋 EDA — NAB (Numenta Anomaly Benchmark)

먼저 /Users/cracker/Developer/DNN/secant/FRAMEWORK.md 를 읽어라. 연구 목적, RQ1~4, 선정 체크리스트, 공용 환경 규칙이 있다.

목표: NAB가 RQ1~4(Point/Collective/Contextual 비교)를 검증할 수 있는 데이터셋인지 증거로 판단한다.

할 일:
1. NAB 공식 저장소(github.com/numenta/NAB)에서 data/ 와 labels/ (combined_windows.json, combined_labels.json)를 data/nab/ 에 받는다. 특히 realAWSCloudwatch, realKnownCause, realTweets(참고), artificialWithAnomaly를 다룬다.
2. 스크립트 scripts/eda_nab.py 로 계산:
   - 파일별: 길이, 기간, 수집 간격(불규칙/결측 포함), 이상 window 수, window 길이(시점 수), 이상 시점 비율, 파일 처음 15%(NAB probationary) 이후 정상 학습 구간 길이
   - 주기성: ACF로 일/주 주기 강도, STL 분해 계절성 강도(Fs = max(0, 1 - Var(R)/Var(S+R))) 
   - 추세·수준 변화, 변동성
   - 라벨 해석: NAB의 window는 이상 "시점" 주변을 넓게 감싼 구간이다. combined_labels(시점)과 combined_windows(구간)의 차이를 정리하고, 이것이 point-wise 평가·VUS-PR에 주는 영향을 설명한다.
3. 이상 유형 분류: realAWSCloudwatch + realKnownCause의 모든 이상 window를 하나씩 보고 Point / Collective / Contextual / 판단불가 중 하나로 수작업 규칙 기반 분류한다. 분류 규칙(예: 라벨 시점 값이 정상 분포 z>4 이고 1~2 시점에서 끝나면 Point; 연속 구간의 수준/형태 변화면 Collective; 값 자체는 정상 범위인데 같은 시간대/주기 기준으로 벗어나면 Contextual)을 먼저 문서에 적고, 각 window에 대해 근거 수치를 표로 남긴다. 그림(eda/nab/figs/*.png)은 window마다 앞뒤 맥락이 보이게 그린다.
4. 체크리스트 7개 항목 각각에 대해 NAB 점수(충족/부분/미충족)와 근거를 쓴다.

산출물 (이 경로만 편집):
- data/nab/, scripts/eda_nab.py (및 필요시 scripts/nab_*.py), eda/nab/ (csv 표, 그림)
- reports/eda_nab.md : 결론 3줄 → 데이터 요약표 → 라벨 해석 → 유형별 사례 수 표(파일×유형) → 체크리스트 표 → 이 데이터로 어떤 RQ를 검증할 수 있고 없는지 → 추천 사용 방식(어떤 파일을, 어떤 split으로)

완료 증거: 스크립트가 처음부터 다시 실행되어 같은 표를 재생성함(실행 명령을 보고서 끝에 기록). worker_done에 결론 3줄과 유형별 사례 수를 요약해서 보내라.
다른 워커가 같은 secant/ 폴더에서 data/<다른 이름>, reports/eda_<다른 이름>.md 를 작성 중이다. 그 파일들은 건드리지 마라. .venv 를 재생성하지 마라.
Placement: this machine (local), the user named it.
