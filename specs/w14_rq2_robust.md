Task: RQ2 결론 강건성 확인 2건 + rank 결합 동점 수정 1건

먼저 읽어라 (상대 경로는 /Users/cracker/Developer/DNN/secant 기준): reports/RESULTS.md (메인 초안, 4절·6절·9절), reports/results_e5.md (H1, H2), reports/results_e1_e3_raw.md (E2), src/train.py, src/models.py, scripts/evaluate.py, scripts/e4_combine.py.

현재 RQ2 결론: 같은 입력 길이에서 LSTM-AE가 LSTM보다 구간 이상 PR-AUC가 0.11 낮고, 학습 효과가 무작위와 구분되지 않는다. 이 결론이 "복원 점수 정의"나 "대조 방식"에서 온 것은 아닌지 확인한다.

## A. 복원 점수 정의 바꾸기 (창 전체 오차)
현재 복원 점수는 t에서 끝나는 창의 마지막 좌표 오차다. 대안: 같은 창의 W개 좌표 복원 오차 평균(창 전체 오차, 시점 t에 기록, 미래 정보 없음).
- synth_eval, LSTM-AE 12h와 MLP-AE 24h, seed 0,1,2, 무작위 대조군 포함. 학습은 결정적이므로 기존 기록과 val 손실·best_epoch가 같은지 확인하라.
- 같은 평가(공통 집계 3종, 임계값 규칙)로 구간 이상·세부 유형별 PR-AUC, 그리고 E2와 같은 짝 비교: LSTM-AE(창 전체) − LSTM(시점), 학습 − 무작위.
- 결과 원점수는 results/scores/synth_eval/lstm_ae_fullwin/ 처럼 새 모델 이름으로 저장. 기존 파일은 건드리지 않는다.

## B. 주입 전 같은 시점과 비교 (E5 H1 후속)
진폭 축소 사건마다 "주입하지 않은 같은 원천·같은 시각"의 점수와 짝지어 비교한다. synth_eval 시계열의 test 구간에서 사건 위치만 원래 정상 값으로 되돌린 대조 시계열을 만들 수 있다(원천 데이터는 data/eval/synth_eval manifest의 source와 eda/sources 또는 inject_v2 원천 로더 참고. 방법을 문서화하라). 대조 시계열은 data/ 에 쓰지 말고 results/e5b/ 아래 임시 파일로 둔다.
- 모델: LSTM 24h, LSTM-AE 12h(끝점, 창 전체 둘 다), MLP-AE 24h, 구간 통계. seed 0,1,2.
- 사건 시점마다 (주입 후 점수 − 주입 전 점수)의 부호 비율과 중앙값. "복원 모델은 진폭 축소에서 점수가 오히려 내려간다"는 가설을 판정.
- 대표 그림 2장 (주입 전/후 값과 점수).

## C. rank 결합 동점 수정 (보조 결과)
E5 H2: 백분위가 1.0에서 포화되어 동점이 생긴다. 수정 규칙(사전 고정): 각 탐지기의 백분위 = (val 정상 점수 중 현재 값 이하 비율), 다만 val 최댓값을 넘으면 1 + (현재 표준화 점수 − val 최대 표준화 점수)로 연장. 결합은 최댓값. H-learned, H-baseline, H-dev 세 구성에 대해 E4와 같은 표(전체, 유형별, 유형 최저, 원천 최저, 최고 단일과의 짝 비교)를 낸다. 본 E4 결과는 바꾸지 말고 "rank-ext"로 추가.

## 산출물
- scripts/rq2_robust.py, results/tables/rq2_robust/, results/figures/rq2_robust/, reports/results_rq2_robust.md
- 보고서: 결론 3줄 → A, B, C 각 절(무엇을, 왜, 결과 표, 판정) → 기존 결론이 바뀌는지 한 줄씩. 이 보고서는 판정을 써도 된다. 수치로 뒷받침되지 않는 말은 "추정".
문체: 완결 문장, 처음 나오는 용어 풀이와 예시, 이유와 수치. 한국어.
편집 범위: 위 산출물 경로, results/scores/synth_eval/ 아래 새 모델 이름 폴더, results/e5b/. src/는 새 점수 함수가 필요하면 추가만(기존 동작 불변, 테스트 추가). evaluate.py는 기존 출력 해시 불변 조건에서만.
판단이 필요하면 ask. 완료 증거: pytest, 결정성 확인 로그, 재실행 해시 일치. worker_done에 A·B·C 핵심 수치와 RQ2 결론 변화 여부.
Placement: this machine (local), the user named it.
