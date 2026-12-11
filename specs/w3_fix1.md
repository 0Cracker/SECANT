검증 결과 수정 요청 (Contextual 주입 설계).

문제: eda/synth/figs/nyc_taxi_contextual.png 에서 phase_value는 이웃 대비 약 4배 점프(3,600 → 17,000), phase_shift도 구간 경계에서 급변한다. 맥락 정보 없이 직전값 차분이나 이동평균 잔차만으로도 잡히므로, Point/Collective와 구별되는 Contextual 검증이 안 된다(RQ3 무효화 위험).

요구:
1. Contextual 주입은 "국소적으로 매끄럽고 전체 분포 안이며, 시간대/요일 맥락을 알아야만 이상"이어야 한다. 예시:
   - day_profile_swap: 하루(또는 반나절) 전체를 다른 요일/다른 날의 프로파일로 교체(평일↔주말). 경계는 1~2시간 선형/코사인 블렌딩으로 연결.
   - peak_missing / peak_shift: 일간 피크를 제거하거나 수 시간 이동하되 경계 블렌딩.
   - 기존 phase_value(단일 시점)는 Contextual에서 제외하거나 "Point-like contextual"로 분리 표기.
2. 유형 타당성 검증(필수, 수치로): 각 주입 유형에 대해 맥락 없는 국소 탐지기 2개(직전값 차분 |x_t − x_{t−1}|, 최근 W시점 이동평균 잔차)와 맥락 탐지기 1개(학습 시간대·요일 중앙값 잔차)를 같은 주입 데이터에 적용해 PR-AUC와 Event Recall(검증 99백분위 임계값)을 표로 낸다. 기대: Point는 국소 탐지기로 쉽게, Contextual은 국소 탐지기로 어렵고 맥락 탐지기로 쉬워야 한다. 기대와 다르면 파라미터를 조정하고 그 과정과 최종 값을 기록한다. 이 표가 "주입 유형이 의도한 정보를 요구한다"는 근거다.
3. 같은 검증을 Collective(수준 이동, 진폭 축소, 분산 증가)에도 적용해, Collective가 단일 시점 차분보다 구간 통계로 더 잘 잡히는지 확인한다.
4. nyc_taxi는 30분 간격·주간 주기가 강하므로 요일 맥락(주간 프로파일)도 사용 가능하다. 학습 구간이 3,503행(약 73일)이라 요일·시각별 표본이 약 10개임을 감안해라.
5. reports/eda_benchmarks_synth.md 를 갱신하고(주입 표, 그림, 위 타당성 표 추가), inject.py PASS 로그를 다시 붙여라. 그림 eda/synth/figs/*contextual*.png 도 갱신.
편집 범위는 이전과 같다.
