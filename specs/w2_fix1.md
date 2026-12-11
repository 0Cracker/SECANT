검증 결과 수정 요청 (Contextual 자동 분류 기준).

문제: eda/aiops_kpi/selected_examples_01.png 의 02번(431a8542…:127, Contextual)은 2.0 → 7.0 수준의 국소 급등 3개다. 전역 P1–P99 안이라 Contextual이 됐지만, 직전값 차분만으로 명백히 잡히는 국소 이상이다. 현재 규칙은 "국소적으로는 정상처럼 보이고 시간대 맥락을 알아야만 이상"이라는 Contextual의 핵심 조건을 검사하지 않는다. RQ3 사례 수가 과대계상됐을 수 있다.

요구:
1. Contextual 규칙에 국소 비탐지성 조건을 추가한다. 예: 사건 시점의 국소 잔차(양옆 정상 이웃 중앙값 대비, 국소 강건 척도 단위)가 3 미만인 비율 ≥ 2/3, 그리고 사건 경계에서의 점프 |x_start − x_{start−1}|, |x_end+1 − x_end| 가 국소 정상 차분 분포의 99백분위 이하. 이 조건을 만족하지 못하는 기존 Contextual 후보는 Collective(또는 Point) 규칙으로 재판정한다.
2. 재판정 전후 유형별 사례 수 표(Microsoft, AIOps; 전체/test/결측·경계 미접촉 test)를 보고서에 추가한다.
3. 남은 Contextual 후보 전부(또는 20건 초과 시 무작위 20건)의 그림을 만들어 육안 검수하고, 판정을 visual_review 형식으로 기록한다. KPI별 집중도도 다시 보고한다.
4. 같은 국소 비탐지성 기준을 NAB nyc_taxi 의 Contextual 3건(data/nab, eda/nab/windows.csv의 evidence 구간)에 적용해 결과만 보고서에 한 줄로 적는다(NAB 파일은 수정하지 마라).
5. reports/eda_cloud_candidates.md 갱신, 재실행 해시 확인.
편집 범위는 이전과 같다.
