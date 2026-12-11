Task: 일주기 제거(seasonal_removal) 주입 수정. dev seed에서 한 번만 고친다.

먼저 /Users/cracker/Developer/DNN/secant/FRAMEWORK.md, reports/eda_injection_v2.md, scripts/inject_v2.py 를 읽어라. 모든 상대 경로는 secant/ 기준이다.

문제 (확인된 사실):
- 일주기 제거는 이상 구간에서 하루 패턴을 빼 값을 평균 쪽으로 누르는 주입이다.
- eval 관문 통과 0건. 원인은 시작 경계의 한 칸 점프다. 예: nyc_taxi에서 2,800 → 23,000. 그래서 직전값 차분이 구간 통계보다 잘 잡는다 (nyc_taxi 사건 재현율 구간 통계 0.429, 직전값 차분 0.643). 나머지 두 원천에서는 구간 통계 PR-AUC가 직전값 차분보다 낮았다.
- 그림: eda/explain/seasonal_removal.png

할 일:
1. inject_v2.py의 seasonal_removal만 고친다. 다른 세부 유형의 생성 결과는 바이트 단위로 바뀌면 안 된다 (해시로 증명).
   - 시작점과 끝점을 하루 패턴 값이 train 평균과 가까운 시각에서 고른다 (예: |일주기 성분| 이 하위 20% 인 시각). 규칙을 문서화한다.
   - 경계 연결(cosine blending) 길이를 늘린다. 후보 2~3개만 dev에서 시험한다.
2. 조정은 synth_dev 에서만 한다. 같은 유형 타당성 관문(직전값 차분, 이동평균 잔차, 달력 중앙값 잔차, 구간 통계)을 원천별로 돌려 표로 낸다. 시험한 설정 전부와 결과를 기록한다 (고른 것만 쓰지 말 것).
3. 설정을 고정한 뒤 eval seed로 seasonal_removal 사건만 한 번 다시 생성하고, eval 관문 표를 한 번 계산한다. eval 결과로 다시 조정하지 않는다. 통과 못 하면 그대로 "한계"로 보고한다.
4. 유형 성격 메모: 이 이상은 "값은 정상 범위인데 시각에 맞지 않는다"는 점에서 Contextual과 겹친다. 달력 중앙값 잔차의 결과도 함께 보고하고, 보고서에서 "유형이 애매한 보조 결과"로 다룬다고 적는다.
5. 수정 전후 그림 1장 (같은 사건 위치, 경계 확대): eda/explain/seasonal_removal_v3.png

산출물(이 경로만 편집): scripts/inject_v2.py (seasonal_removal 관련 부분만), data/eval/synth_dev/, data/eval/synth_eval/ (seasonal_removal 시계열과 events/manifest 해당 행만), eda/synth/, eda/explain/seasonal_removal_v3.png, reports/eda_injection_v2.md (새 절 "일주기 제거 수정" 추가)
다른 워커가 src/ 와 tests/ 를 수정 중이다. 건드리지 마라.

보고서 문체: 사람이 바로 읽고 이해하게 쓴다. 완결된 문장, 처음 나오는 용어는 뜻과 작은 예시, 규칙마다 이유와 수치. 메모체 금지. 한국어.
완료 증거: dev/eval 관문 표, 다른 세부 유형 파일 해시 불변 확인 로그, scripts/check_contract.py data/eval/synth_dev data/eval/synth_eval PASS. worker_done에 dev 선택 설정과 eval 통과 사건 수(원천별) 요약.
Placement: this machine (local), the user named it.
