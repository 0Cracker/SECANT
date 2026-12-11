# SECANT 보고서 세션 인수인계

아래 내용을 새 세션의 첫 메시지로 붙여 넣으면 바로 이어서 작업할 수 있습니다.

---

SWE-3052 Intro to DNN (2026 가을, 성균관대, Prof. Tamer Abuhmed) 기말 프로젝트 **SECANT** (SErver Cpu Analysis and aNomaly deTection)의 **보고서를 작성하는 세션**입니다. 실험은 다른 세션에서 계속 진행 중입니다.

## 1. 이 세션의 일
1. **한국어 보고서 초안 작성** → 내가 직접 수정해 최종본을 만듦 → 그 수정본을 받아 **영어 보고서로 작성**하는 것까지
2. 작성 중에 생기는 질문(결과 해석, 근거 확인, 표현 등)에 답하기
3. 팀원 기여도는 보고서에 넣지 않음 (제출 ZIP의 별도 contribution statement, 맨 마지막에 진행)
4. 보고서는 학부 과제 수준으로 간결하게: 과제 요구 항목 중심, 어렵고 복잡한 내용(VUS 구현 검증, 무작위 F1 기준선, 파일별 상세 사례 등)은 빼거나 짧게

## 2. 작업 환경 — 먼저 읽을 것
- 저장소: https://github.com/TranserZ/secant , 로컬 원본: `/home/min-gi/Desktop/2026_2/introduction_to_deep_neural_network/secant`
- **원본 폴더에서는 실험 세션이 작업 중**이다 (브랜치 `exp/smoothing` 위에 커밋 안 된 변경 + 백그라운드 학습). 원본 폴더에서 브랜치를 바꾸거나 파일을 수정하거나 docker 실험을 돌리지 말 것.
- 보고서는 **별도 git worktree**에서 작성한다:
  ```bash
  cd /home/min-gi/Desktop/2026_2/introduction_to_deep_neural_network/secant
  git fetch origin
  git worktree add ../secant-report -b docs/report origin/exp/smoothing
  ```
  → `../secant-report/report/report_ko.md`에 작성. 최신 실험 결과(CSV, 그림)는 원본 폴더의 `results/`를 **읽기만** 한다.
- 협업 규칙: `CONTRIBUTING.md` (브랜치 → PR, 커밋 `<type>: msg`). push할 때마다 `history/YYYY-MM-DD_요일.md`에 기록 (사용법 `history/instruction.md`). 문서는 한국어.
- 열린 PR: #3(Step 4) ← #4(LSTM-AE, seed, W) ← #5(평활 ablation) 순서로 쌓여 있음. #1, #2는 main에 merge됨.

## 3. 반드시 지킬 원칙 (지금까지 사용자와 합의한 것)
- **모든 수치는 CSV와 대조한 뒤 쓴다.** 기억이나 문서 속 숫자를 그대로 옮기지 말 것 (이전에 표를 옮기다 틀린 적이 있음). 출처: `results/metrics/<run>.csv`의 `TOTAL` 행, `results/metrics/summary_*.csv`
- **근거가 확실해야 한다.** 지표·방법은 선행연구를 인용하고, 우리가 만든 부분은 "(우리 설계)"로 구분한다. 근거 없는 주장 금지. 확인하지 않은 내용은 쓰지 않는다.
- **test 결과로 설정을 고르지 않았다**는 점을 유지: 기본값(W = 48, 평활 없음, RevIN 사용, 임계값 val 99 백분위)은 미리 정한 값이며 ablation은 보고만 한다.
- 좋아 보이는 결과의 **착시**를 함께 쓴다 (예: 긴 연속 판정이 한 구간으로 묶여 F1이 높아 보이는 문제). 실패한 실험도 그대로 보고한다.
- 계획을 물으면 파일을 고치기 전에 이해하기 쉽게 먼저 설명한다.

## 4. 자료 위치
| 자료 | 위치 |
|---|---|
| 상세 정보 (방법·설계 결정·모든 결과·관찰·참고문헌) | `INFORMATION.md` ← **가장 먼저 읽을 것** |
| 실행 방법 | `README.md` |
| 작업 기록 (왜 그렇게 했는지, 실패 과정) | `history/2026-11-*.md`, `2026-12-07_Mon.md`, `2026-12-08_Tue.md` |
| 과제 요구사항 | 사용자 메모리 `final-project-swe3052` (보고서: problem, dataset, methods, experiments, results, limitations, references / 채점: 문제 정의, 강의 개념의 올바른 구현, baseline 비교, 평가·해석, 재현성, 보고서·데모 명확성, 개인 기여) |
| 수치 | `results/metrics/*.csv` (파일별 + TOTAL), `summary_seeds.csv`, `summary_seeds_ewma.csv`, `summary_window.csv`, `summary_smoothing.csv`, `summary_pretrain.csv`, (예정) `summary_ablation.csv` |
| 그림 | `results/figures/eda_overview.png`, `results/figures/<run>/<파일>.png` (test 구간 실제값·예측값 / 점수·임계값), `results/figures/<run>/loss_<파일>.png` (손실 곡선) |
| EDA | `notebooks/01_eda.ipynb` |
| 코드 | `src/` (data, train, pretrain, ucr, detect, evaluate, vus, visualize, models/), `scripts/` (check_*, run_experiments.sh, summarize_runs.py) |

## 5. 프로젝트 요약 (작성 출발점 — 수치는 반드시 CSV로 재확인)
- **문제**: 서버 CPU 사용률을 LSTM으로 예측(또는 복원)하고, 실제값과의 차이(이상 점수)가 임계값을 넘으면 이상으로 판정. 이름은 할선(secant line)에서 따옴.
- **데이터**: NAB (commit ea702d7) CPU 파일 8개, 5분 간격. 방법 A 분할 train 45% / val 15% / test 40% (test 이상 구간 10개), train·val 안의 이상 구간은 마스킹, train 정상 시점 통계로 z-score, 윈도우 W = 48, h = 1.
- **모델**: Persistence, Moving Average, Window MLP, Vanilla RNN, LSTM(메인 1), LSTM-AE(메인 2, Malhotra 2016 아이디어, latent 16). 모두 hidden 64, 2층, dropout 0.2, **RevIN**(Kim T. et al., ICLR 2022). 파일마다 모델을 따로 학습(Hundman 2018 방식), Adam, MSE, grad clip 1.0, early stopping.
- **평가**: 주 지표 **VUS-PR**(Paparrizos et al., PVLDB 2022, 저자 코드와 일치 검증). 보조로 구간 단위 P/R/F1(Hundman 2018 §4.1, error_buffer 6), 무작위 기준(VUS-PR 0.203, F1은 같은 flag_rate 무작위), **학습 안 한 모델 기준선**(Kim et al., AAAI 2022 §4.1).
- **핵심 결과**
  1. 학습하면 예측(MAE)은 크게 좋아지지만(0.67 → 0.47~0.49) 탐지 향상은 작다 (VUS-PR 0.27 → 0.30~0.31).
  2. RevIN 없이 학습한 RNN/LSTM은 tanh 때문에 학습 범위 밖 수준을 예측하지 못함 (cc0c53 test 평균 z = +14) → RevIN 도입, 끈 결과는 ablation.
  3. LSTM-AE가 처음엔 크게 앞섬 (VUS-PR 0.437 vs LSTM 0.307) — 하지만 **학습 안 한 LSTM-AE도 0.388**. 점수가 윈도우 평균 오차라서 생긴 효과.
  4. **예측 오차를 평활(EWMA, Hundman 2018)하면 LSTM이 1위**: seed 5개 VUS-PR LSTM 0.522 ± 0.005 > LSTM-AE 0.497 ± 0.003 > MLP 0.493 > RNN 0.481. 단 F1·FP는 LSTM-AE + EWMA가 가장 좋음 (F1 0.590, FP 9.2). → "예측 기반 vs 복원 기반"보다 "점수를 시간에 걸쳐 모으는지"가 더 중요.
  5. seed 5개: LSTM이 5번 모두 MLP·RNN보다 높음 (차이 작음, 경향으로만 보고).
  6. W ablation: W가 길수록 VUS-PR 상승, MAE 악화. LSTM-AE는 긴 W에서 F1 착시.
  7. 강의 연결: clipping 없이 lr 3e-3이면 vanilla RNN 손실이 0.107에서 멈춤 (기울기 폭발), clipping 켜면 ~0.
  8. UCR 사전학습(all 250개 / similar 13개): MAE는 좋아지지만(0.488 → 0.459) VUS-PR은 모든 설정에서 낮아짐 (0.306 → 0.274~0.300) → 가설 지지 안 됨. 추가 학습 없이 쓰면 크게 나쁨.
  10. ablation: horizon h = 6이면 평활 없이도 VUS-PR 0.364 (점수가 h개 오차 평균 → 평활과 같은 효과). early stopping 없으면 MAE 0.573 (overfitting). clipping·latent·임계값 방식은 차이 없음.
  9. 한계: test 이상 구간 10개, 수준 이동 파일 2개(cc0c53, e47b3b)에서 평활하거나 복원 기반인 모델은 test의 65~79%를 이상으로 판정, fe7f93은 모든 모델이 놓침.

## 6. 보고서 목차 (합의안)
| # | 섹션 | 상태 |
|---|---|---|
| 1 | Introduction — 필요성, 이름 유래, 연구 질문, 기여 | 작성 가능 |
| 2 | Background & Related Work — LSTM, 예측/복원 기반 탐지, 평가 문제, RevIN | 작성 가능 |
| 3 | Dataset — NAB 8개, EDA, 분할 방식 A, 마스킹, 정규화, 윈도우 | 작성 가능 |
| 4 | Methods — 4.1 문제 정의 / 4.2 모델 / 4.3 학습 / 4.4 이상 판정 / 4.5 전이학습 | 작성 가능 |
| 5 | Evaluation Protocol — 구간 F1, VUS-PR, 무작위·학습 안 한 모델 기준선, VUS 검증 | 작성 가능 |
| 6 | Experiments & Results — 6.1 주요 비교 / 6.2 학습 안 한 모델 / 6.3 예측 vs 복원 (평활) / 6.4 seed / 6.5 전이학습 / 6.6 ablation / 6.7 파일별 사례 | 작성 가능 |
| 7 | Discussion — 예측 ≠ 탐지, 점수 형태, 지표의 함정, 강의 개념 연결 | 작성 가능 |
| 8 | Limitations | 작성 가능 |
| 9 | Conclusion & Future Work | 작성 가능 |
| 10 | References | 작성 가능 (`INFORMATION.md` 6장) |
| A | 부록: 재현성 (Docker, 명령, 하이퍼파라미터, 파일별 표) | 작성 가능 |
| B | 팀원 기여도 | 보고서에서 제외 (별도 문서, 마지막에) |

## 7. 실험 상태
- 계획한 실험은 모두 완료 (2026-12-08): 결과는 `INFORMATION.md` 2장 "전이학습", "Ablation: 학습·모델 설정", `summary_pretrain.csv`, `summary_ablation.csv`
- 브랜치 `exp/pretrain-ablation`(PR, #5 위에 쌓임)에 있음. worktree를 이미 만들었다면 `git merge origin/exp/pretrain-ablation`으로 문서를 받으면 됨
- 보고서용 종합 그림(모델 비교 막대그래프 등)은 아직 없음 — 필요하면 이 세션에서 만들어도 됨 (원본 폴더 `results/`를 읽어 worktree 쪽 `report/figures/`에 저장)

## 8. 첫 작업
1. `INFORMATION.md`, 최근 history 2개, `summary_*.csv`를 읽고 이해한 내용을 짧게 보고
2. worktree 생성 후 `report/report_ko.md`에 목차 뼈대 작성 (간결하게, 기여도 제외)
3. 섹션별 초안을 작성하되, 각 섹션을 쓰기 전에 무엇을 어떤 근거로 쓸지 먼저 짧게 설명
