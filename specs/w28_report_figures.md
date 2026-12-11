# W28: 최종 보고서 그림 5장

작업 루트: /Users/cracker/Developer/DNN/secant. Python은 `.venv/bin/python`(matplotlib 설치됨). 그림 속 글자는 영어로 쓴다(영어판 보고서와 영상에서도 재사용). 수치는 결과 파일에서 스크립트로 읽고 손으로 적지 않는다.

## 배경
한국어 보고서 초안 `reports/REPORT_ko.md`에 `[그림 N: ...]` 자리가 있다. 기존 그림 3장(그림 5 amplitude_reduction, 그림 6 gain_vs_periodicity, level_shift)은 `results/stat_compare/figures/`에 있다. 새로 만들 그림은 아래 5장이다. 보고서 본문은 수정하지 않는다(리드가 삽입).

## 그림 (모두 `reports/figures/`에 PNG 200dpi + SVG, 생성 스크립트 `scripts/report_figures.py` 한 명령)
1. **fig1_fixed_threshold.png — 고정 임계값의 실패.** 강한 일주기 실제 원천 하나(예: `data/eval/synth_eval2`의 `outbound-14` 또는 `purchase-04` 계열 중 Contextual이나 국소 스파이크가 들어간 것)에서 시험 구간 며칠을 그린다. 고정 임계값 두 개(낮 피크 기준, 새벽 기준)를 수평선으로 그리고, 낮 피크 기준이면 새벽 이상을 놓치고 새벽 기준이면 매일 낮에 오탐이 나는 것을 표시한다. 같은 구간의 STL 잔차 점수와 그 경보선(검증 정상 99백분위)을 아래 패널에 그려 대비한다. STL 잔차는 `scripts/stat_compare.py`의 `detector_score`와 `results/stat_compare/dev_window_choice.json`의 창으로 계산한다.
2. **fig2_data_split.png — 데이터 흐름도.** 원천 20개 → 개발 11 / 평가 9 분리(평가는 최종 평가 전까지 봉인) → 원천마다 시간순 학습 60% / 정상 검증 15% / 시험 25% → 시험 구간에만 15개 세부 유형 주입 → synth_dev2 184계열·사건 1,090 / synth_eval2 239계열·사건 1,157. 실제 라벨 데이터 NAB(22원천)·Microsoft(17원천)는 옆 가지로 "robustness only, no type labels". 숫자는 `data/eval/source_split.json`, 각 manifest, events.csv에서 읽어 맞는지 assert한다.
3. **fig3_scoring_flow.png — 점수 계산 흐름도.** recent window (+ calendar features) → detector (prediction / reconstruction / statistical) → raw error per time step → anomaly score → alert if score ≥ 99th percentile of normal validation scores. 학습 없는 대조군(same architecture, untrained)이 같은 흐름을 탄다는 것을 작은 가지로 표시.
4. **fig4_heatmap_6x3.png — 핵심 결과 히트맵.** `results/stat_compare/pr_auc.json`에서 rolling_z, stl_resid, rolling_stats, stat_hybrid_fisher, lstm, lstm_ae, mixed__fuse_fisher × Point/Collective/Contextual PR-AUC. 칸에 값(소수 3자리) 표기, 통계/딥러닝 행 묶음 구분선, 행 이름은 Rolling Z-score, STL residual, Rolling statistics, Statistical hybrid, LSTM prediction, LSTM autoencoder, Hybrid (DL + stat). 색맹 안전한 순차 팔레트 하나.
5. **fig7_demo_series.png — 실제 계열 시연.** NAB 또는 Microsoft 실제 라벨 계열 하나(`results/scores/real_nab_v3` 또는 `real_microsoft_v3` 저장 점수 사용, P3에서 열린 데이터)에서 값 + 라벨 구간 음영, 그 아래 패널로 LSTM, LSTM autoencoder, calendar median(또는 STL residual) 점수와 각자의 경보선. 사건이 2개 이상 있고 모델 간 차이가 보이는 계열을 고르되, 고른 기준을 스크립트 주석과 보고서에 적는다. 점수 읽기는 `scripts/p3_final.read_data`(dataset=real_nab 또는 real_microsoft, workspace=results)를 쓰고 경보선은 `src.scoring.fit_thresholds`.

## 수정 범위
새 파일만: `scripts/report_figures.py`, `reports/figures/*`, `reports/w28_figures.md`. 기존 파일 수정 금지.

## 끝났다는 증거
`reports/w28_figures.md`: 그림마다 파일 링크, 한국어 캡션 초안 2~3문장(무엇을 보여주는지, 읽는 법), 사용한 계열과 선택 이유, 그림 속 숫자의 출처. 재현 명령 실행 로그. 그림을 직접 열어 글자 겹침·잘림이 없는지 확인했다고 적는다.
