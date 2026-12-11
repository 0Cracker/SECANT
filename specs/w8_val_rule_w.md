Task: val 창 규칙 수정 + W 후보를 시간 단위로 정의

먼저 /Users/cracker/Developer/DNN/secant/FRAMEWORK.md, reports/PLAN.md (4.1절), reports/compute_budget.md, src/data.py, src/train.py, src/scoring.py 를 읽어라. 모든 상대 경로는 secant/ 기준이다.

문제 (확인된 사실):
- src/data.py window_ends(fit_split="val") 은 창의 W개 시점이 모두 val 안에 있고 모두 정상일 때만 창을 만든다. 이 창은 train.py의 early stopping(val 손실)에 쓰인다. 임계값(scoring.fit_thresholds)은 이미 정상 val 시점마다의 점수를 쓴다.
- 이 규칙 때문에 Microsoft app1-01(val 69시점, 정상 최장 연속 28), app1-05(val 139, 최장 46)는 W=48에서 val 창이 0개라 학습이 불가능하다. 이 두 계열에 Microsoft test Point 13건 중 6건, Collective 25건 중 3건이 있어 뺄 수 없다.
- 그 결과 모든 모델의 W가 24로 묶였다. W를 데이터 두 개가 정하면 안 된다.

할 일:
1. val 창 규칙을 바꾼다: 점수를 매기는 마지막 시점(예측 모델은 target t, 복원 모델은 창의 마지막 시점)이 val 안의 정상이면 된다. 창의 앞부분은 train까지 이어져도 된다(train이 val보다 앞이라 미래 누수 없음).
   - 창 입력 안에 이상 시점이 들어가는 경우를 어떻게 할지 두 안을 비교해 수치로 보고하라: (a) 허용, (b) 입력 안의 이상 시점을 train 정상 중앙값이나 0(z-score)으로 대체하고 마스크. app1-01, app1-05, 그리고 val 창이 원래 충분한 계열 2개에서 W=24/48/96일 때 val 창 수와 early stopping 선택 epoch, val 손실을 표로. 추천안 하나를 고르고 이유를 적어라.
   - 학습(train) 창 규칙은 바꾸지 않는다. 학습 창은 전부 정상이어야 한다.
2. tests/ 에 테스트 추가: 새 규칙에서 미래 값 누수 없음, train 창 규칙 불변, app1-01 같은 짧은 val에서 W=48 창이 생김.
3. W 후보를 "시점 수"가 아니라 "시간"으로 정의한다. 같은 W=24가 1분 간격에서는 24분, 60분 간격에서는 하루다. 데이터 간격은 1, 5, 30, 60분이 있다 (manifest.json의 interval).
   - 후보안 예: 짧음 2시간, 중간 12시간, 하루. 각 간격에서 시점 수로 바꾸면 얼마인지, 최소 4 최대 96 같은 상·하한이 필요한지 표로 제안하라.
   - 모든 평가 데이터(data/eval/synth_eval, real_nab, real_microsoft)에 대해 새 val 규칙으로 각 후보가 가능한지(학습 창 수, val 창 수) 표를 만들어라. 불가능한 칸은 원인과 함께.
   - 모델별 W는 synth_dev에서 고른다는 계획이다. 이번 작업은 후보 정의와 가능성 확인까지만 하고, 고르는 실험은 하지 않는다. 1회 학습 시간이 60초를 넘을 후보가 있으면 표시하라 (compute_budget.md 실측 기준, 필요하면 소수만 재측정).
4. 결과를 reports/val_rule_and_w.md 에 쓴다: 결론 3줄, 규칙 전후 비교 표, (a)/(b) 비교, W 후보 표, 가능성 표, 남은 문제.

산출물(이 경로만 편집): src/data.py, src/train.py (필요한 만큼만), tests/, scripts/check_windows.py (새로), reports/val_rule_and_w.md
다른 워커가 scripts/inject_v2.py 와 data/eval/synth_* 를 수정 중이다. 건드리지 마라. PLAN.md 는 메인이 고친다.

보고서 문체: 사람이 바로 읽고 이해하게 쓴다. 완결된 문장, 처음 나오는 용어는 뜻과 작은 예시, 규칙마다 이유와 수치. 메모체 금지. 한국어.
완료 증거: pytest 전체 통과 로그, scripts/check_windows.py 재실행 명령과 출력. worker_done에 추천 val 규칙과 W 후보표 요약.
Placement: this machine (local), the user named it.
