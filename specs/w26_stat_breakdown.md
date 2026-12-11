# W26: 통계 vs 딥러닝, 세부 유형 분해와 창 길이 민감도

작업 루트: /Users/cracker/Developer/DNN/secant. Python은 `.venv/bin/python`. 보고서는 한국어, 전문 용어는 처음 나올 때 한 줄 풀이(FRAMEWORK.md 규칙). 수치는 스크립트로 계산한 값만.

## 배경
리드가 `scripts/stat_compare.py`에서 통계 탐지기 3종(rolling_z, stl_resid, rolling_stats)과 통계 3종의 Fisher 결합(stat_hybrid_fisher)을 만들고, P3에서 끝난 딥러닝 모델(lstm, lstm_ae, mixed__fuse_fisher)과 synth_eval2의 Point/Collective/Contextual 세 범위에서 비교한다. 창 길이는 synth_dev2에서만 골랐다(`results/stat_compare/dev_window_choice.json`). 리드 실행 결과 JSON은 `results/stat_compare/`에 몇 분 안에 생긴다. 사전등록 밖 탐색 분석이다.

## 할 일 (`scripts/stat_breakdown.py`, 리드 모듈의 함수를 import해서 재사용)
1. **세부 유형 분해.** 모델 목록: rolling_z, stl_resid, rolling_stats, stat_hybrid_fisher, lstm, lstm_ae, mixed__fuse_fisher, moving_average, segment_statistics, calendar_median, context_lstm_calendar. 세부 유형(`hc_measure.SUBTYPES`의 15개 키, 전역 3σ·5σ와 seasonal_removal 포함)마다 원천 평균 PR-AUC와 원천 부트스트랩 95% CI. 축약은 P3와 같게(원천·시드·키 안에서 먼저 평균, 원천 단위 재추출, `hc_measure.bootstrap_scores` 재사용). 사건 재현율(검증 정상 99백분위 경보선, `p3_final.point_frames`)도 같이.
2. **창 길이 민감도.** 세 통계 탐지기를 2h/12h/24h 각각으로 eval에서 계산해 Point/Collective/Contextual PR-AUC를 표로 낸다. 이것은 선택이 아니라 민감도 확인이다. 보고서에 "dev에서 고른 창이 eval 최적과 같은지, 다르면 손실이 얼마인지"를 쓴다.
3. **원인 사례.** 통계와 딥러닝이 크게 갈리는 세부 유형 2개(차이 절대값 최대)를 골라, 사건 하나씩 그림(값, 라벨, 두 탐지기 점수와 경보선)을 `results/stat_compare/figures/`에 PNG로 저장하고 왜 갈리는지 한 문단씩 설명한다(예: amplitude_reduction에서 표준편차 비율 점수가 평평한 창을 잡는지).

## 수정 범위
새 파일만: `scripts/stat_breakdown.py`, `results/stat_compare/breakdown/`, `results/stat_compare/figures/`, `reports/w26_stat_breakdown.md`. `scripts/stat_compare.py`, `results/p3/`, `results/scores/` 수정 금지. 리드 코드에 문제가 보이면 고치지 말고 보고한다. eval을 읽을 때 `SECANT_OPEN_EVAL=1`.

## 끝났다는 증거
`reports/w26_stat_breakdown.md`: 결론 먼저 세 줄, 세부 유형 표(15행 × 모델), 창 민감도 표, 사례 그림 2개 링크와 설명, 생성 명령.
