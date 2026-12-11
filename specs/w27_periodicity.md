# W27: 원천 성질(일주기 강도, 학습 길이)과 학습 이득의 관계

작업 루트: /Users/cracker/Developer/DNN/secant. Python은 `.venv/bin/python`. 보고서는 한국어, 전문 용어는 처음 나올 때 한 줄 풀이(FRAMEWORK.md). 수치는 스크립트로 계산한 값만.

이 문서는 리드가 원천별 결과를 보기 전(2026-12-11)에 고정한 분석 계획이다. 판정 규칙을 결과를 본 뒤 바꾸지 않는다. 바꿀 필요가 생기면 바꾸지 말고 보고서에 "규칙대로의 판정"과 "제안"을 따로 쓴다.

## 질문
통계 기법이 딥러닝과 대등하거나 나았던 결과(reports/stat_compare.md)가 (1) 일주기가 강한 원천을 고른 선별 때문인지, (2) 학습 구간이 짧아서인지, (3) 둘 다 아닌지 원천 단위로 확인한다. 새 학습은 하지 않는다. 사전등록 밖 탐색 분석이다.

## 데이터
- 원천 20개: synth_dev2의 11개 + synth_eval2의 9개. 원천 목록과 성질은 `data/eval/source_split.json`과 reports/w16_harness.md의 원천 표(간격, 학습 일수, 일 ACF, STL 일주기 강도)를 쓴다. 표 값을 스크립트로 다시 읽거나 계산해 쓰고, 손으로 옮기지 않는다.
- 점수: 딥러닝은 `results/scores/synth_dev2`, `results/scores/synth_eval2`의 저장 점수(P3와 같은 창, 시드 0~2). 통계 기법 rolling_z, stl_resid, rolling_stats는 `scripts/stat_compare.py`의 `detector_score`와 `results/stat_compare/dev_window_choice.json`의 창으로 두 데이터셋 모두에서 계산한다. 읽기는 `scripts/p3_final.read_data`를 쓰고 eval은 `SECANT_OPEN_EVAL=1`.

## 지표 (원천 × 유형)
- 유형 범위는 `hc_measure.TARGETS` RQ1(Point), RQ2(Collective), RQ3(Contextual).
- 비교하는 모델들의 점수가 모두 유한한 공통 시점에서 PR-AUC를 계산한다(`p3_final.pair_rows` 방식). 원천 안에서 세부 유형·강도 복제본을 먼저 평균하고, 세부 유형을 평균, 시드를 평균한다(`hc_measure.scope_values`와 같은 순서).
- **주 지표 g1 = LSTM − STL 잔차** (단일 대 단일, 최댓값 선택 편향 없음).
- 보조 지표 g2 = max(lstm, lstm_ae, context_lstm_calendar) − max(rolling_z, stl_resid, rolling_stats). Hybrid는 통계 기준선을 포함하므로 제외.
- 원천 종합값 = 그 원천에서 정의된 유형들의 g 평균. 원천이 유형을 갖지 않으면(예: Contextual 미주입) 그 유형만 빠진다.
- 원천 성질: STL 일주기 강도 s, 학습 일수 d, 학습 시점 수 n, 간격 Δ.

## 판정 규칙 (원천 종합값 g1 기준, 순서대로 적용)
- 약한 주기 = s < 0.50 (W16 선정 기준과 같은 경계). 강한 주기 = s ≥ 0.50.
- ρ_s = Spearman(s, g1), ρ_d = Spearman(d, g1), 원천 20개(값이 있는 원천).
1. **D (구분 불가)**: 약한 주기 원천에서 모든 비교 탐지기(lstm, lstm_ae, context_lstm_calendar, rolling_z, stl_resid, rolling_stats) 중 최고 PR-AUC의 원천 평균이 0.30 미만.
2. **A (선별 영향)**: ρ_s ≤ −0.30 그리고 (약한 주기 평균 g1 − 강한 주기 평균 g1) ≥ +0.05 그리고 outbound-10, outbound-22 두 원천의 g1이 모두 60분 간격 강한 주기 원천의 g1 중앙값보다 큼.
3. **C (데이터 길이)**: A가 아니고, ρ_d ≥ +0.30 그리고 |ρ_d| > |ρ_s|.
4. **B (관계 없음)**: 위 어느 것도 아님.
- 같은 규칙을 g2와 유형별로도 계산해 보조로 보고한다. 판정은 g1 종합값 하나로 한다.
- ρ의 원천 부트스트랩 95% 구간(1,000회, 시드 0)은 서술용으로만 보고한다. 검정·p값은 내지 않는다.
- 개발 원천은 딥러닝 후보 선택에 쓰였으므로 모든 표와 그림에서 dev/eval을 구분 표시하고, eval 원천만으로 계산한 ρ_s, ρ_d도 함께 적는다.

## 산출물
- `scripts/w27_periodicity.py` (한 명령 재현), `results/stat_compare/periodicity/sources.csv`(원천 × 유형 × 모델 PR-AUC, g1, g2, s, d, n, Δ, split), `summary.json`(ρ, 묶음 평균, 판정 단계별 조건 값과 참/거짓, 최종 판정).
- 그림 `results/stat_compare/figures/gain_vs_periodicity.png`(가로 s, 세로 g1, 점=원천, dev/eval 모양 구분, 5분/60분 색 구분, outbound-10·22 이름 표시, s=0.50 세로선)와 `gain_vs_train_days.png`(가로 d). 유형별 소형 패널 추가 가능.
- `reports/w27_periodicity.md`: 결론 먼저(판정 A/B/C/D와 그 근거가 된 조건 값), 원천 표, 그림 링크, 섞임(약한 주기 원천 대부분이 5분 CPU이고 학습이 짧음)에 대한 서술, 한계, 재현 명령.

## 수정 범위
위 새 파일만. 기존 파일(`scripts/stat_compare.py`, `results/p3/`, `results/scores/`, 기존 보고서)은 수정 금지. 리드 코드에서 문제를 찾으면 고치지 말고 보고한다.

## 끝났다는 증거
재현 명령 실행 로그, summary.json의 판정 필드, 그림 2장, 보고서. 스스로 원천 2개를 골라 g1을 손으로 다시 계산(독립 경로)해 sources.csv와 일치함을 보고서에 적는다.
