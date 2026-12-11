Task W24: 리드의 작업 기록 검토 (읽기 전용, 다른 모델의 교차 검토)

파일을 수정하지 마라. 작업을 다시 하지 마라. 사용자가 주의해야 할 점을 찾는 것이 목적이다.

읽을 것 (상대 경로 기준 /Users/cracker/Developer/DNN/secant):
- .audit/v3-hillclimb.tsv (리드의 결정 기록, 행마다 evidence 경로가 있다)
- reports/PLAN_v3.md, reports/PREREG_v3.md, reports/p3_final.md, results/hillclimb/decision.tsv, results/p3/primary.json
- 필요하면 각 행의 evidence 경로
- 리드 대화 기록: /Users/cracker/.claude/projects/-Users-cracker-Developer-DNN/daa973a0-46ee-4027-8507-c59d2d4b34d9.jsonl (크다. 필요한 부분만 rg로 찾아 읽어라. 예: "Holm", "검정력", "segstat_calres", "종료")

찾을 것:
1. 근거가 약하거나 evidence 경로가 실제로 그 주장을 보여 주지 않는 행.
2. 대화 기록에서 검증했다고 말했지만 실제로 확인한 흔적이 없는 단계.
3. 돌아보면 위험한 선택: 결과를 본 뒤 규칙을 바꾼 것처럼 보이는 곳(2.1~2.3절의 각 수정이 정말 후보 점수를 보기 전이었는지 decision.tsv 순서와 대조), 범위가 커진 곳, 증상만 덮은 곳.
4. 사용자가 대충 훑으면 놓칠 공백. 특히 최종 결론(P3)의 해석에서 과장이나 누락.

출력: reports/w24_trail_review.md 에 쓰지 말고, worker_done 본문에 지적 목록만 적는다. 지적마다 .audit 행 번호(헤더 제외 1부터) 또는 파일:줄, 무엇이 문제인지 한 문장, 심각도(높음/중간/낮음). 지적이 없으면 "지적 없음". 한국어.
Placement: this machine (local), the user named it.
