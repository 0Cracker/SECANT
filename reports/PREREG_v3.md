# SECANT v3 최종 평가 사전 등록 초안

최종 평가는 `synth_eval2`에서 RQ별 후보와 개발셋에서 고정한 기준을 비교한다. 실제 자료에서는 RQ4 결합의 성능이 NAB 대표 시점과 Microsoft 원 시점 라벨에서도 이어지는지 확인한다. 후보·대조 모델 이름은 P2 종료 후 채움. 이름, 설정, 시드, 결합 계수 파일과 문서 지문을 잠근 뒤 P3에서 평가를 한 번 실행한다.

## 비교 목록

| ID | 자료 | 질문과 비교 범위 | 후보 이름 | 기준 고정 규칙 |
| --- | --- | --- | --- | --- |
| S1 | `synth_eval2` | RQ1 Point, 국소 크기 2·3·4·6과 전역 1·2σ |  | 같은 구조와 시드의 미학습 모델 |
| S2 | `synth_eval2` | RQ1, S1과 같은 사건 |  | 개발셋 RQ1 최고 학습 없는 기준선 |
| S3 | `synth_eval2` | RQ2 Collective, 수준 이동·진폭 축소·분산 증가 |  | 같은 구조와 시드의 미학습 모델 |
| S4 | `synth_eval2` | RQ2, S3과 같은 사건 |  | 개발셋 RQ2 최고 학습 없는 기준선 |
| S5 | `synth_eval2` | RQ3 Contextual, 요일 교체·피크 소실·한가한 시각에 피크 이식 |  | 같은 구조와 시드의 미학습 모델 |
| S6 | `synth_eval2` | RQ3, S5와 같은 사건 |  | 개발셋 RQ3 최고 학습 없는 기준선 |
| S7 | `synth_eval2` | RQ4, 세 유형 평균 중 최솟값 |  | 개발셋 RQ4 유형 최저 PR-AUC가 가장 높은 단일 탐지기 |
| N1 | `real_nab` | RQ4, 대표 시점 기준 전체 |  | S7과 같은 단일 탐지기 |
| M1 | `real_microsoft` | RQ4, 원 시점 라벨 기준 전체 |  | S7과 같은 단일 탐지기 |

후보 이름은 **P2 종료 후 채움**. RQ마다 개발셋 유지 판정을 받은 후보 중 최고 한 개를 고정한다. 같은 RQ의 모든 행에서 동일한 후보를 비교한다. 유지 후보가 없으면 해당 행에 미실행과 사유를 기록한다. 개발셋에서 확정된 대조를 모든 대응 행에 그대로 가져간다. `oracle_type`은 개발 진단에서 유형을 알고 고른 참조치로만 기록한다. 주 검정은 표의 최대 9건이며 P3 결과를 보고 비교를 추가하지 않는다.

## 지표와 라벨

- **합성 주 지표.** `synth_eval2` test의 원점수로 시점 PR-AUC(average precision)를 계산한다. 배치 사건 전부를 포함한다. 변형 계열을 원천·시드·세부 유형 안에서 먼저 평균하고, 세부 유형과 원천에 같은 비중을 준다. RQ4는 Point, Collective, Contextual의 원천 평균을 각각 구해 가장 낮은 값을 주 지표로 사용한다. RQ4에는 일주기 제거를 포함한 모든 세부 유형이 들어간다. [측정 정의](../scripts/hc_measure.py), [평가셋 잠금](../data/eval/synth_eval2/LOCK.json)
- **합성 보조 지표.** manifest의 `type_gate_passed=true` 계열에 배치된 사건만 포함한 시점 PR-AUC, VUS-PR, 사건 재현율을 보고한다. VUS-PR은 라벨 경계 주변의 허용 폭을 바꿔가며 정밀도와 재현율을 요약하며 E4 상한 100시점을 사용한다. 사건 재현율은 사건 안에서 경보가 한 번 이상 발생한 사건의 비율이다. 검증 정상 점수 50개 이상에서 맞춘 99백분위를 경보선으로 사용하며, 조건 미달이면 임계값 기반 수치와 분모를 표시한다. [주입 관문과 임계값](w16_harness.md), [VUS-PR 설정](../configs/e4.yaml)
- **NAB 주 지표.** `real_nab` test의 `label_point`를 양성 여부로 사용한 시점 PR-AUC다. `label_point=1`은 NAB 배포본 `combined_labels.json`에 적힌 공식 대표 타임스탬프와 관측 시각이 일치하는 행이다. 예를 들어 같은 공식 구간 안에 대표 시점 두 개가 있으면 그 두 행을 양성으로 채점한다. 그 외 시험 행은 음성이다. 배포본에서 공식 구간 밖에 있는 대표 시점도 포함한다. 같은 점수의 보조 평가는 `combined_windows.json`을 양 끝 포함으로 옮긴 `label`의 시점 PR-AUC와 공식 구간별 사건 재현율이다. [NAB 라벨의 출처와 예외](eda_nab.md#라벨-해석), [실제 평가 라벨 계약](eda_real_eval.md#라벨-신뢰성-메모)
- **Microsoft 주 지표.** `real_microsoft` test의 원본 이진 `label`을 사용한 시점 PR-AUC다. 인접한 이상 시점을 묶은 사건과 검수 유형은 보조 해석에 쓴다. 시험 구간에 걸친 양성 시점은 원 시점 라벨대로 평가한다. NAB와 Microsoft는 원천별 PR-AUC를 각각 구하고 원천에 같은 비중을 준다. [Microsoft 경계 사건과 원 라벨](eda_real_eval.md#라벨-신뢰성-메모)

비교 양쪽에서 유한 점수가 있는 같은 시점·원천·시드만 짝짓는다. 양성 시점이 없는 계열의 PR-AUC는 비우고 계열 수와 분모를 공개한다. 통계 기준선의 결과는 시드 0·1·2에 동일하게 사용한다.

## 추정과 판정

짝 차이는 후보에서 기준의 주 지표를 뺀 값이다. 95% 신뢰구간은 같은 원천을 양쪽에서 함께 복원추출해 계산한 1,000개 유효 차이의 2.5백분위와 97.5백분위다. 난수 시드는 0이다. RQ4는 각 재추출에서 두 모델의 유형별 원천 평균과 최솟값을 다시 구한다. 예를 들어 세 유형의 평균이 0.70, 0.62, 0.50이면 그 재추출의 값은 0.50이다.

주 비교의 양측 p값은 원천별로 후보와 기준의 점수 묶음을 교환하는 짝 순열 검정으로 계산한다. 원천이 15개 이하이면 가능한 교환을 전부 계산한다. 그보다 많으면 난수 시드 0으로 10,000회 교환하고 관측값을 포함해 p값을 계산한다. 순열에서도 RQ4의 유형별 평균과 최솟값을 다시 구한다. 실제로 실행한 주 비교의 p값 전체에 Holm 보정을 한 번 적용해 가족 단위 유의수준 0.05를 사용한다. 관문 통과 결과, VUS-PR, 사건 재현율, NAB 공식 구간 결과에는 추정치와 분모를 함께 싣는다.

짝 차이의 95% 신뢰구간이 0을 포함하면 **“차이 없음”**으로 쓴다. 0을 포함하지 않아도 Holm 보정 p값이 0.05를 넘으면 **“Holm 보정 후 차이 확인 안 됨”**으로 쓴다. 신뢰구간이 0을 제외하고 Holm 보정 p값이 0.05 이하일 때 차이의 부호에 따라 **“후보가 높음”** 또는 **“후보가 낮음”**으로 쓴다. 원천 수가 부족해 구간을 계산할 수 없는 경우 **“판정 보류”**로 쓴다.

## 후보 고정 (2026-12-10, 리드, P2 종료 후)

P2 결과(decision.tsv, PLAN_v3 2.2·2.3절)를 반영해 위 표의 빈칸을 아래 목록으로 대체한다. 주 검정은 아래 12건이며 Holm 보정을 이 12건에 한 번 적용한다. 학습 없는 기준선 목록에 `segstat_calres`를 추가한다(PLAN_v3 2.2). 기준을 높이는 쪽의 변경이다.

| ID | 자료 | RQ / 질문 | 후보 | 기준 | 사건 범위 |
| --- | --- | --- | --- | --- | --- |
| S1 | synth_eval2 | RQ1 학습 효과 | `context_lstm` | `context_lstm_untrained` | RQ1 대상 사건 |
| S2 | synth_eval2 | RQ1 기준선 대비 | `context_lstm` | `moving_average` | RQ1 대상 사건 |
| S3 | synth_eval2 | RQ2 원래 질문: 복원 대 예측 | `lstm_ae` | `lstm` | RQ2 대상 사건 |
| S4 | synth_eval2 | RQ2 최고 복원 모델의 학습 효과 | `ae_timecond` | `ae_timecond_untrained` | RQ2 대상 사건 |
| S5 | synth_eval2 | RQ2 최고 복원 모델 대 기준선 | `ae_timecond` | `segstat_calres` | RQ2 대상 사건 |
| S6 | synth_eval2 | RQ3 학습 효과 | `context_lstm_calendar` | `context_lstm_calendar_untrained` | Contextual 전부 |
| S7 | synth_eval2 | RQ3 기준선 대비 | `context_lstm_calendar` | `calendar_median` | Contextual 전부 |
| S8 | synth_eval2 | RQ4 결합 대 최고 단일 | 혼합 `fuse_fisher` | `context_lstm_calendar` | 유형 최저 |
| R1 | synth_eval2 | 표현 효과 (학습 없음) | `segstat_calres` | `segment_statistics` | RQ2 대상 사건 |
| R2 | synth_eval2 | 표현 효과 (학습 안 한 신경망) | `ctx_calres_mse_untrained` | `calendar_median` | Contextual 전부 |
| N1 | real_nab | RQ4 실제 자료 | 혼합 `fuse_fisher` | `context_lstm_calendar` | 대표 시점 PR-AUC |
| M1 | real_microsoft | RQ4 실제 자료 | 혼합 `fuse_fisher` | `context_lstm_calendar` | 원 시점 PR-AUC |

혼합 `fuse_fisher` 구성원: `lstm`, `context_lstm_calendar`, `segment_statistics`, `calendar_median`. 매개변수가 없어 개발 계수를 쓰지 않는다.

보조(Holm 밖, 추정치와 CI만): `ctx_lstm_ens` 대 max(미학습, `moving_average`) (RQ1), `ctx_calres_mse` 대 `calendar_median` (RQ3), RQ별 학습 이득 표 전체, 1일·1주 메아리 오탐(`context_lstm`, `context_lstm_calendar`, `ctx_calres_mse`, `lstm`), 정상 오탐률, 같은 오탐 예산(전체 1%)에서 사건 재현율과 합집합 재현율(W18b 정의), 관문 통과 사건만 쓴 PR-AUC, VUS-PR, NAB 공식 구간, 실제 자료에서 모든 모델의 PR-AUC 표.

창 길이, 은닉, 학습 설정, seed 0·1·2는 개발 측정과 같다. 학습 모델은 평가 원천마다 그 원천의 train으로 새로 학습한다. 이 절 아래로 P3 결과를 본 뒤 비교를 추가하거나 바꾸지 않는다.
