Task W18: PLAN_v3 P1, 결합 방식 보정과 실제 데이터 지표 사전 고정 (RQ4)

먼저 읽어라 (상대 경로 기준 /Users/cracker/Developer/DNN/secant): reports/PLAN_v3.md (1절 D7·D8, 2절, 2.1절, 4절 RQ4), reports/w16_harness.md, reports/RESULTS.md 6·7절, reports/results_e4_raw.md, reports/results_rq2_robust.md C절, scripts/e4_combine.py, scripts/hc_measure.py, results/hillclimb/decision.tsv.

목표: RQ4 "결합하면 모든 유형에서 고르게 잡는가"를 공정하게 다시 시험한다. 지금 진단은 "보완성은 있다(상한 94.6% 대 최고 단일 85.2%). 그러나 보정하지 않은 점수 결합이 그 보완성을 희석한다"이다.

## A. 결합 방법 (synth_dev2에서만 측정)
입력은 hc_measure가 synth_dev2에서 저장한 기존 모델 점수다(results/hillclimb/baseline). 새로 학습하지 않는다. 구성원은 사전에 고정한다: 이론 기반 {lstm, lstm_ae, context_lstm}, 학습 없는 {moving_average, segment_statistics, calendar_median}, 혼합 {lstm, context_lstm_calendar, segment_statistics, calendar_median}.
1. `fuse_pmin` p값 보정 결합: 각 탐지기 점수를 val 정상 점수 분포에서 꼬리 확률 p = (val 점수 중 현재 이상인 비율, 0이면 1/(n+1)보다 작게 외삽: val 최댓값 넘는 부분은 표준화 거리로 순위 유지)로 바꾸고, 결합 점수 = −log(min p × 탐지기 수). 
2. `fuse_fisher`: Fisher 결합 −2 Σ log p.
3. `fuse_stack` dev 학습 결합: 탐지기별 −log p를 특징으로 로지스틱 회귀. 학습은 synth_dev2의 원천 단위 교차검증(leave-one-source-out)으로만 평가해 같은 원천을 학습과 평가에 같이 쓰지 않는다. 최종 계수는 dev2 전체로 학습해 저장(P3에서 그대로 사용).
4. `oracle_type` 이상적 선택 상한: 사건 유형을 알 때 그 유형의 dev2 최고 단일 탐지기 점수를 쓴다. 상한 보고용, 후보 아님.
기존 max/mean/rank-ext 결과도 같은 표에 넣는다.

## B. 측정
- hc_measure --rq 4 와 같은 정의(Point, Collective, Contextual 원천 평균 중 최솟값)와 같은 신뢰구간 방식으로 계산한다. hc_measure.py는 수정하지 말고, 그 함수를 import해서 scripts/fusion_v3.py에서 쓴다. 출력 JSON 형식을 hc_measure와 같게 맞춘다.
- 학습 이득 대신 RQ4는 "최고 단일 모델 대비 차이"도 함께 낸다(짝 부트스트랩 CI).
- 결합마다 decision.tsv에 rq=4 한 줄. 유지 판정은 PLAN_v3 2.1.

## C. 실제 데이터 지표 사전 고정 (점수 계산하지 않음)
reports/PREREG_v3.md 초안을 쓴다: P3 최종 평가에서 실행할 비교 목록(RQ별 후보 대 기준, 최대 12개), 주 지표(synth_eval2 시점 PR-AUC, 배치 사건 전부), 보조 지표(관문 통과 사건만, VUS-PR, 사건 재현율), 실제 데이터 주 지표 = NAB 대표 시점 기준 PR-AUC와 Microsoft 시점 PR-AUC, 보조 = NAB 공식 구간, Holm 보정, 판정 문구 규칙(신뢰구간이 0을 포함하면 "차이 없음"). 후보 모델 이름 칸은 비워 두고 "P2 종료 후 채움"으로 표시한다. NAB 대표 시점의 정의는 기존 eda/real_eval 산출물에서 가져와 문서에 명시한다.

## 산출물
scripts/fusion_v3.py, results/hillclimb/rq4/, decision.tsv 행, reports/w18_fusion.md, reports/PREREG_v3.md.
보고서: 결론 3줄 → 결합별 표(유형 최저, 유형별, 최고 단일 대비, 상한 대비 회수율 = (결합 − 최고 단일) / (상한 − 최고 단일)) → 판정 → 남은 문제. 완결 문장, 용어 풀이와 예시, 한국어.

편집 범위: 위 산출물 경로와 tests/ 추가만. src/, scripts/hc_measure.py, data/ 수정 금지. 다른 워커(W17)가 src/와 results/hillclimb/rq2/를 동시에 작업한다. decision.tsv 는 두 워커가 함께 쓰므로, 행을 추가할 때 파일을 다시 읽고 끝에 붙여라(덮어쓰기 금지).
완료 증거: pytest 통과, 결합별 JSON, 교차검증 로그. worker_done에 결합별 유형 최저 PR-AUC, 최고 단일 대비 차이와 CI, 상한 대비 회수율을 적는다.
판단이 필요하면 ask.
Placement: this machine (local), the user named it.
