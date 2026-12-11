# W25: 통계 탐지기 3종 독립 재구현과 교차 검증

작업 루트: /Users/cracker/Developer/DNN/secant. Python은 `.venv/bin/python`. 보고서는 한국어, 전문 용어는 처음 나올 때 한 줄 풀이(FRAMEWORK.md 규칙).

## 배경
리드가 `scripts/stat_compare.py`에 통계 탐지기 3종을 추가해, P3에서 이미 끝난 딥러닝 모델(lstm, lstm_ae, 혼합 Fisher)과 synth_eval2에서 비교하고 있다. 결과는 `results/stat_compare/pr_auc.json`, `contrasts.json`, `event_recall_fpr.json`, `dev_window_choice.json`에 생긴다(리드 실행 중, 몇 분 내 생성). 이 비교는 사전등록 밖의 탐색 분석이다.

## 할 일
1. **`scripts/stat_compare.py`를 먼저 읽지 말고**, 아래 정의만 보고 `scripts/stat_compare_verify.py`에 세 탐지기를 독립 구현한다. 공통: 점수는 인과적(시점 t 점수는 t 이하 값만 사용), train 구간 점수는 NaN, 하한 floor = 1e-3 × (정상 train 값 표준편차), 0이면 1e-6. 창 w = `src.run.window_steps(horizon, interval_minutes)`와 2 중 큰 값.
   - rolling_z: |x_t − mean(x_{t−w..t−1})| / max(std_ddof0(x_{t−w..t−1}), floor)
   - stl_resid: train 구간에 `statsmodels STL(period=manifest period_daily, robust=True)` 적합. 위상(index mod period)별 seasonal 평균을 계절 프로필로 사용. 탈계절값 d = x − 프로필. 추세 = d의 직전 max(w,3)개 중앙값(t 제외). 잔차 r = d − 추세. 점수 = |r| / (1.4826 × train 잔차의 MAD), MAD가 0이면 floor.
   - rolling_stats: 최근 w개(t 포함) 평균·표준편차(μs, σs)와 그 직전 period_daily개 기준창(μr, σr). σ는 floor로 하한. 점수 = max(|μs−μr|/σr, |log(σs/σr)|).
2. 점수를 P3와 같은 축약기로 평가한다: `scripts/p3_final.py`의 `read_data`, `pair_estimate`, `STATISTICAL` 등록(단일 시드 처리), `hc_measure.TARGETS`의 RQ1(Point)/RQ2(Collective)/RQ3(Contextual) 범위. eval을 읽으려면 `SECANT_OPEN_EVAL=1`. 창은 `results/stat_compare/dev_window_choice.json`의 `chosen` 값을 쓴다(파일이 아직 없으면 생길 때까지 다른 단계 먼저).
3. 인과성 단위 테스트 `tests/test_stat_detectors.py`: 임의 시계열에서 t 이후 값을 바꿔도 t까지의 점수가 같은지, train NaN, 상수 구간에서 유한값인지 확인. 리드 구현(`scripts/stat_compare.py`의 `detector_score`)과 너의 구현 둘 다에 적용한다.
4. 대조: 네 PR-AUC(유형별 원천 평균과 95% CI)를 `results/stat_compare/pr_auc.json`과 비교. 차이가 1e-6을 넘으면 원인을 찾아 어느 쪽이 정의와 다른지 판정한다. 이 단계에서만 리드 코드를 읽어도 된다.

## 수정 범위
새 파일만: `scripts/stat_compare_verify.py`, `tests/test_stat_detectors.py`, `results/stat_compare/verify/`, `reports/w25_stat_verify.md`. 기존 파일, 특히 `scripts/stat_compare.py`와 `results/p3/`, `results/scores/`는 수정 금지. 리드 구현에 버그가 있으면 고치지 말고 보고한다.

## 끝났다는 증거
- `reports/w25_stat_verify.md`: 결론 먼저(일치/불일치), 탐지기×유형 9칸의 두 구현 값과 차이 표, 불일치 원인, pytest 결과 줄.
- `.venv/bin/python -m pytest tests/test_stat_detectors.py -q` 통과 로그.
