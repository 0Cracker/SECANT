# SECANT 단변량 벤치마크와 유형별 주입 실험

- **RQ1–3은 통제 주입으로 검증하고 TAB으로 교차 확인한다.** TAB의 공식 메타데이터는 시계열별 유형을 제공하며, 학습 구간에 이상 라벨이 없는 Contextual 시계열은 27개다.
- **RQ4는 혼합 주입과 공개 원본 평가를 병행한다.** TSB-AD-U와 UCR은 이진 이상 라벨로 전체 성능을 확인하고, 중복 원천은 한 번만 집계한다.
- **Contextual 사례를 정상 프로파일 교체로 다시 만들었다.** 두 원천의 기본 시험에서 차분과 이동평균의 사건 재현율은 0, 달력 기준은 1이었다. 미주입 대조에서도 재현율 1이 나온 인공 일주기는 보조 증거로 해석한다.

## 벤치마크 비교

SECANT의 Point는 전체 분포에서 튀는 한 시점, Collective는 여러 시점이 만드는 비정상 패턴, Contextual은 시간대 같은 조건을 알아야 이상으로 보이는 관측이다. 사건 수는 이진 시점 라벨에서 연속된 `1`을 한 구간으로 센 값이다. 예를 들어 `[0, 1, 1, 0, 1]`은 길이 2와 1의 사건 두 개다.

| 벤치마크 | 공개 배포와 단변량 구성 | 유형 메타데이터 | 라벨과 평가 도구 |
|---|---|---|---|
| **TAB** · Qiu 외, PVLDB 2025 | 공식 Drive 자료에 접근해 단변량 15개 원천의 1,635개 시계열을 저장했다. 논문은 다변량 29개 데이터셋도 제공한다. 단변량 배포 원천은 GAIA, ECG, IOPS, KDD21(UCR), MGAB, NAB, YAHOO, NASA-MSL-new, NASA-SMAP-new, Daphnet, GHL, Genesis, OPPORTUNITY, SMD, SVDB다. | **시계열 단위 `type_value`**. 저자 설명상 전문가 5인의 투표로 `Global`, `Contextual`, `Shapelet`, `Seasonal`, `Trend`, `mix` 중 하나를 부여했다. 관측 CSV에는 채널과 이진 `label`만 있고, 사건 단위 유형 필드가 없다. `mix`에서는 어떤 사건이 어느 유형인지 구분할 수 없다. | `train_lens`, `test_lens`를 제공한다. 공개 코드에는 Average Precision, ROC-AUC, 구간 AUC, VUS-PR/ROC와 라벨 기반 F1 계열이 구현돼 있다. TAB 자체 VUS-PR은 라벨 사건 길이 중앙값의 두 배를 최대 완충 길이로 쓴다. [TAB 논문 §4.1·§5.3](https://arxiv.org/html/2506.18046v1) · [공식 배포](https://github.com/decisionintelligence/TAB) · [점수 지표 코드](https://github.com/decisionintelligence/TAB/blob/main/ts_benchmark/evaluation/metrics/classification_metrics_score.py) · [라벨 지표 코드](https://github.com/decisionintelligence/TAB/blob/main/ts_benchmark/evaluation/metrics/classification_metrics_label.py) |
| **TSB-AD-U** · Liu·Paparrizos, NeurIPS 2024 | 공식 ZIP에서 원천 23개, 시계열 870개를 확인했다. UCR 228개, YAHOO 259개, WSD 111개 등이 포함된다. 공개 파일 목록은 `Tuning` 48개, 균형 표집 `Eva` 350개, `Eva-Full` 822개다. 이 분할은 시계열 간 목록이다. | **배포본 공통 유형 필드 없음**. CSV는 `Data,Label`, 파일명은 원천·도메인·`tr`·`1st`를 담는다. 논문은 TODS 원천에 유형별 합성 이상이 있다고 설명한다. 내려받은 TSB-AD-U의 TODS 15개도 이진 라벨만 제공하므로 유형을 쓰려면 원본 사건과의 대응을 별도로 검증해야 한다. | 저자가 수작업으로 문제 시계열을 거르고, 여러 탐지기로 재검토해 신뢰도가 낮은 구간을 분할하거나 경계를 확장했다. 이진 라벨 정제 절차이며 정상 학습 구간을 보장하지는 않는다. `TSB_AD.evaluation.metrics.get_metrics`가 내장 VUS-PR과 Average Precision 등을 반환한다. [TSB-AD 논문 §4.1·부록 B.1](https://papers.nips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf) · [공식 배포와 파일 목록](https://github.com/TheDatumOrg/TSB-AD) · [내장 지표 코드](https://github.com/TheDatumOrg/TSB-AD/blob/main/TSB_AD/evaluation/metrics.py) |
| **UCR Anomaly Archive** · Wu·Keogh | 대학 공식 ZIP에서 단변량 250개를 확보했다. 심전도, 산업 계측, 보행, 전력 등 실제 신호를 포함하며 원본 이상과 인공 변형 사례가 섞여 있다. | **표준 유형 필드 없음**. 제공 슬라이드에는 일부 사건의 생성 과정이 서술돼 있다. 예를 들어 특정 심장 박동의 진폭 감소가 설명돼 있지만, 이 설명을 세 유형으로 일괄 변환할 수 있는 매핑은 없다. | 파일명 끝의 `train_end_start_end`에 정상 학습 길이와 시험 이상 시작·끝이 있다. 저자 문서의 인덱스는 1부터 시작하고 사건 끝을 포함한다. 위치 탐지와 모델 초기 검증에 적합하다. 각 파일에 사건이 한 개라 파일별 Event Recall은 0 또는 1이며 여러 사건이 섞이는 운영 환경의 알람 부담을 보기 어렵다. [저자 자료 페이지](https://wu.renjie.im/research/anomaly-benchmarks-are-flawed/#ucr-time-series-anomaly-archive) · [공식 ZIP과 원본 슬라이드](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip) |

TAB은 후보 탐지기 중 하나라도 ROC-AUC 0.85를 넘는 시계열을 남기는 선별 절차를 사용했다. ROC-AUC는 정상보다 이상에 높은 점수를 주는 순위를 보는 지표다. 따라서 TAB 전체 결과는 이 선별 조건을 거친 자료에 대한 성능으로 해석한다. KDD21의 파일명 243개가 UCR의 원본 파일명과 일치했다. TSB-AD-U에도 UCR과 NAB가 들어가므로 세 모음의 결과를 합쳐 독립 반복으로 세면 같은 원천이 과대표집된다. [TAB 논문 §4.1.2](https://arxiv.org/html/2506.18046v1#S4.SS1.SSS2) · [TSB-AD 공식 원천 목록](https://github.com/TheDatumOrg/TSB-AD/blob/main/Datasets/File_List/TSB-AD-U.csv)

### 다운로드 자료에서 계산한 통계

이상 비율은 전체 이상 시점 수를 전체 시점 수로 나눈 값이다. 길이는 시점 단위이며 `P25–P75`는 중앙 50% 범위다. 아래 사건은 연속 라벨 구간을 뜻하므로, 같은 기록의 여러 채널에 겹치는 사건도 포함한다.

| 자료 | 시계열 / 시점 수 | 시계열 길이 중앙값 [최소–최대] | 이상 비율 | 사건 수 / 1시점 사건 | 사건 길이 중앙값 [P25–P75] / P95 / 최대 |
|---|---:|---:|---:|---:|---:|
| TAB 단변량 | 1,635 / 57,627,687 | 23,703 [1,126–300,262] | 2.9444% | 13,989 / 2,349 | 75 [5–131] / 477 / 6,648 |
| TSB-AD-U | 870 / 33,768,217 | 11,361 [1,000–900,000] | 2.7045% | 34,554 / 26,763 | 1 [1–1] / 151 / 36,435 |
| UCR | 250 / 19,353,766 | 30,066 [6,684–900,000] | 0.2551% | 250 / 3 | 101 [49–268.5] / 651 / 1,701 |

| TAB 원본 유형 → SECANT | 시계열 수 | 학습 구간이 정상 라벨인 시계열 | 해당 정상 학습 시계열의 사건 수 |
|---|---:|---:|---:|
| `Global` → Point | 219 | 91 | 249 |
| `Contextual` → Contextual | 67 | 27 | 116 |
| `Shapelet` → Collective | 1,031 | 481 | 1,507 |
| `Seasonal` → Collective | 163 | 54 | 229 |
| `Trend` → Collective | 42 | 40 | 110 |
| `mix` → 혼합 | 113 | 40 | 유형별 집계에서 제외 |

TAB은 902개, TSB-AD-U는 177개 시계열의 배포 학습 접두 구간에 양성 라벨이 있었다. TSB-AD-U의 6개 시험 구간에는 양성이 없었다. NEK 1개와 YAHOO 5개에서 양성이 모두 `tr` 경계 이전에 있어 시험 사건 재현율을 계산할 수 없다. 균형 표집 `Eva` 350개 중 학습 양성이 없고 시험 양성이 있는 시계열은 315개다. UCR은 250개 모두 학습 양성이 없고 시험 사건이 정확히 한 개였다. TSB-AD-U의 `Stock` 20개가 전체 사건의 72.17%를 차지하므로 원천별 평균과 표본 수를 함께 볼 필요가 있다. [요약](../eda/bench/summary.csv) · [시계열별 통계](../eda/bench/series.csv) · [원천별 집계](../eda/bench/by_source.csv) · [사건 길이 분포](../eda/bench/event_length_histogram.csv)

`scripts/eda_bench.py --fetch`는 TAB 공식 ZIP의 중앙 디렉터리를 읽고 HTTP 바이트 범위 요청으로 단변량에 해당하는 부분만 받았다. 약 1.99 GB 전체 ZIP 중 데이터 멤버 접근에 402,943,701바이트를 요청했다. `data/tab/series/`에 단변량 CSV를, `data/tab/DETECT_META.csv`에 단변량 메타데이터 행을 저장했다. `data/tsb_ad/`에는 공식 단변량 ZIP과 평가 목록, `data/ucr/series/`에는 원본 텍스트 250개를 저장했다. UCR은 대학 ZIP의 각 원본 데이터 항목과 추출 파일의 CRC(파일 내용 확인값)를 대조했다. [다운로드·집계 스크립트](../scripts/eda_bench.py) · [재실행 로그](../eda/bench/eda_bench.log)

### 선정 체크리스트

SECANT의 선택 기준에 따라 2점은 충족, 1점은 조건부 충족, 0점은 미충족으로 매겼다. 모델 학습 시간은 측정하지 않았다. 비용 점수는 관측한 자료 규모와 축소 평가 가능성을 기준으로 판단했다.

| 기준 | TAB | TSB-AD-U | UCR | 통제 주입 |
|---|---|---|---|---|
| 1. 세 유형 사례 | **2** · 세 유형 시계열 확보 | **0** · 공통 유형 필드 없음 | **0** · 공통 유형 필드 없음 | **2** · 세 유형과 혼합을 생성 |
| 2. 정상 학습 길이 | **1** · 학습 중앙값 2,745시점, 이상 포함 파일 다수 | **1** · 중앙값 2,013.5시점, 이상 포함 파일 존재 | **2** · 정상 접두구간 중앙값 9,406시점 | **1** · 정상 학습은 2,419–3,503시점, 원천 두 개 |
| 3. 독립 사건 | **1** · 사건 다수, 같은 원천의 채널·기록 독립성 확인 필요 | **1** · `Stock` 집중과 원천 중복 | **1** · 파일당 1건, 변형끼리 원천을 공유 | **1** · 사건 위치 분리, 정상 원천과 메커니즘 공유 |
| 4. 시간순 분할 | **1** · 경계 명시, 학습 양성 확인 필요 | **1** · `tr` 경계 명시, 학습·시험 양성 확인 필요 | **2** · 정상 접두구간에서 검증 구간 분리 가능 | **2** · 시간순 학습·검증·시험 분할, 시험에만 주입 |
| 5. 라벨 신뢰성과 유형 구분 | **1** · 전문가 시계열 분류, 사건별 유형 미제공 | **1** · 선별·정제된 이진 라벨 | **1** · 명시된 사건 경계와 일부 사례 설명 | **2** · 생성한 사건의 시점·유형·ID가 명확 |
| 6. 시계열·분포 다양성 | **2** · 원천 15개 | **2** · 원천 23개 | **2** · 생체·환경·산업 신호 | **1** · 실제 승차량과 인공 일주기 신호 |
| 7. 규모와 비용 | **1** · 약 5,763만 시점, 유형·원천별 표집 필요 | **1** · 전체 약 3,377만 시점, `Eva` 활용 가능 | **2** · 250개 단변량으로 비교 규모 조절 가능 | **2** · 노트북에서 생성·검증 완료 |
| **합계 / 14** | **9** | **7** | **10** | **11** |

## 유형 통제용 이상 주입

**가설.** 정상 시계열을 공유하고 사건 생성 규칙을 기록하면, 탐지 방식의 차이가 유형과 어떤 관계인지 확인할 수 있다. `nyc_taxi`는 실제 30분 단위 승차량이며, NAB 이상 창과 시간 간격이 끊기는 지점을 제외한 가장 긴 구간을 사용했다. `art_daily_small_noise`는 이상 라벨이 없는 인공 5분 단위 일주기이며 구현 점검용 두 번째 원천이다. 두 원천은 동일한 비율로 앞 60%를 학습, 다음 15%를 검증, 나머지를 시험으로 자르고, 시간대별 통계와 표준편차는 학습에서만 구한다. `nyc_taxi`의 이상 창 바깥에서도 미기록 이상이나 자연 변동이 있을 수 있다. [고정 커밋의 NAB 승차량](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/realKnownCause/nyc_taxi.csv) · [인공 정상 원천](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/data/artificialNoAnomaly/art_daily_small_noise.csv) · [NAB 이상 창](https://github.com/numenta/NAB/blob/ea702d75cc2258d9d7dd35ca8e5e2539d71f3140/labels/combined_windows.json)

정상값을 $x_t$, 주입값을 $y_t$, 학습 전체 표준편차와 중앙값을 $\sigma,\mu$로 둔다. $m_{h(t)}$는 한 시간 단위로 구한 학습 중앙값이며 $c_t=m_{h(t)}-\mu$는 일주기 성분이다. $\sigma_r$은 학습 잔차 $x_t-m_{h(t)}$의 표준편차다. $M_t$는 요일과 시각을 함께 고려하는 달력 중앙값이다. 예를 들어 NYC의 월요일 05:30은 다른 날의 05:30과 구분하며, 학습 3,503시점에서 각 요일·시각 칸에 10–11개 표본이 있다. 요일·시각 표본이 5개 미만이면 요일을 합친 같은 시각 중앙값을 사용한다. 인공 일주기는 칸마다 1–2개여서 전체에 이 대체 규칙을 적용했다.

| SECANT 유형 | 주입 식과 조건 | Lai 외(2021)와의 대응 |
|---|---|---|
| **Point** · `global_spike` | 한 시점에서 $y_t=x_t+k_p\sigma$. 학습 전체 99백분위보다 큰 값만 채택한다. | `point-global` |
| **Collective** · `level_shift` | $y_t=x_t+w_t k_\ell\sigma$. 양쪽 2시간에 걸쳐 수준을 올리고 되돌린다. 원래 구간 표준편차가 $0.5\sigma$ 미만이고 주입값의 구간 65백분위가 학습 97백분위 이상인 상승 사례를 사용한다. | `pattern-trend`에 대응하는 수준 변화 |
| **Collective** · `amplitude_reduction` | $y_t=x_t-w_t(1-a)(x_t-\operatorname{median}_{I} x)$. 구간 $I$의 중앙값을 중심으로 진폭을 줄이고 양쪽 1시간을 연결한다. | 국소 파형 변화인 `pattern-shapelet` |
| **Collective** · `seasonal_removal` | $y_t=x_t-c_t$. 학습에서 추정한 일주기 성분을 제거한다. 원래 시간대 프로파일이 거의 평평한 구간은 제외한다. | 일주기 변화인 `pattern-seasonal` |
| **Collective** · `variance_increase` | $y_t=x_t+k_n\sigma_r z_t$. 원래 값 범위 폭이 $\sigma$ 이하인 구간에 균등 난수를 더한다. $z_t$는 평균 0·표준편차 1로 맞추고 학습 시간대 중앙값을 뺀 원래 구간 잔차와의 공분산이 음수면 부호를 뒤집는다. | 국소 변동이 커지는 `pattern-shapelet` 확장 |
| **Contextual** · `day_profile_swap` | NYC의 자정부터 반나절을 다른 요일 그룹의 같은 시각에 기록된 학습 프로파일로 교체한다. 예를 들어 월요일 출근 시간에 일요일 아침의 승차 패턴을 놓는다. | 달력 맥락이 어긋난 구간으로 `pattern-seasonal`과 겹친다. |
| **Contextual** · `peak_missing` | 인공 일주기의 08:00–20:00에 학습 야간 19:00–07:00의 정상 관측을 연결해 평소의 낮 피크를 없앤다. | 다른 시간대의 정상을 옮기는 `pattern-seasonal` 변형 |

주입 구간 밖에서는 $y_t=x_t$다. Contextual에서 $d_t$를 다른 날이나 시간대에서 가져온 실제 정상 관측이라고 하면 $y_t=x_t+w_t(d_t-x_t)$다. 양쪽 연결부에 쓰는 코사인 가중치 $w=(1-\cos(\pi u))/2$에서 $u$는 연결부의 진행 비율이다. 시작 가중치는 0, 중앙은 1, 끝은 다시 0이다. 양쪽 이음매에서 인접 시점 차분에 추가된 변화는 0이다. 연결부에서는 절대 1차 차분, 절대 2차 차분이 각각 정상 학습 99.5백분위, 90백분위를 넘으면 원래 값의 차분을 키우지 않는 후보만 받았다. 2차 차분은 연속 두 기울기의 변화량으로, 값이 `10, 13, 14`라면 `1−3=−2`다. 후보는 두 달력 프로파일의 가중 절대 차이가 평균 $0.15\sigma$ 이상이고, 주입값 전부가 학습 정상 최솟값과 최댓값 사이에 있을 때 채택한다. [Lai 외 논문 §3.2](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/ec5decca5ed3d6b8079e2e7e7bacc9f2-Paper-round1.pdf)

| 파라미터 | `subtle` | `medium` | `strong` |
|---|---:|---:|---:|
| Point 크기 $k_p\sigma$ | $2.5\sigma$ | $4\sigma$ | $6\sigma$ |
| 수준 이동 $k_\ell\sigma$ | $1.10\sigma$ | $1.60\sigma$ | $2.10\sigma$ |
| 남은 진폭 $a$ | 0.55 | 0.30 | 0.12 |
| 노이즈 크기 $k_n\sigma_r$ | $0.90\sigma_r$ | $1.40\sigma_r$ | $2.10\sigma_r$ |
| Collective 길이 $L$ | 4시간 | 6시간 | 8시간 |

Contextual 길이는 두 원천 모두 12시간이다. 양쪽 연결은 NYC 2시간, 인공 일주기 1시간이다. Contextual의 `subtle`·`medium`·`strong`은 설정을 공유하는 반복이고, 나머지 주입 방식에서는 강도 단계다. 기본 난수 시드 `20261209`로 단일 방식마다 사건을 세 개, 혼합 사례마다 해당 원천의 여섯 방식에서 하나씩 배치했다. 사건 사이에는 정상 시점을 하나 이상 둔다. 전체는 42개 사례와 144개 사건이며 Contextual 사건은 24개다. 종전 단일 시점 `phase_value`와 급격한 경계의 `phase_shift`는 RQ3 사례에서 제거했다. 이전 `phase_value`는 Point와 비슷한 Contextual 사례로 변경 전 그림과 점수에 남겼다. [변경 전 점수](../eda/synth/before/type_validity.csv)

시계열 CSV의 `label`은 0/1, `anomaly_type`은 `normal`/`Point`/`Collective`/`Contextual`, `subtype`은 주입 식, `event_id`는 해당 사례 안의 사건 번호이며 정상은 0이다. `events.csv`의 `[start, stop)`은 0부터 센 시작을 포함하고 끝을 제외한다. Contextual의 `donor_start`는 학습 관측을 가져온 원본 시작 위치이며, `join_step_added`는 양쪽 이음매에서 추가된 최대 순간 변화다. 학습·검증과 라벨 바깥의 값은 원본 그대로 유지됐다. [주입 스크립트](../scripts/inject.py) · [사건 표](../data/synth/seed_20261209/events.csv) · [생성 설정](../data/synth/seed_20261209/manifest.json)

### 예시와 수치 검증

회색 선은 주입 전, 색이 있는 점·선은 주입값, 음영은 사건 라벨이다. Contextual 그림에서는 양쪽 진한 음영이 코사인 연결부를, 보라 점선이 학습 달력 중앙값을 표시한다. 아래는 실제 NYC 승차량의 `medium` 사례다.

![NYC 승차량의 단일 스파이크](../eda/synth/figs/nyc_taxi_point.png)

![NYC 승차량의 수준 이동·진폭 축소·일주기 성분 소실·노이즈 증가](../eda/synth/figs/nyc_taxi_collective.png)

**변경 전**에는 음영 경계에서 수준이 즉시 바뀌었다. **변경 후**에는 같은 시각의 다른 요일 곡선이 양쪽 연결부를 거쳐 이어진다.

![변경 전 NYC의 단일 점프와 급변한 구간 경계](../eda/synth/before/nyc_taxi_contextual.png)

![변경 후 NYC의 프로파일 교체와 양쪽 2시간 연결부](../eda/synth/figs/nyc_taxi_contextual.png)

인공 일주기에는 낮 피크를 없애는 별도 대조를 적용했다. [Point 그림](../eda/synth/figs/art_daily_small_noise_point.png) · [Collective 그림](../eda/synth/figs/art_daily_small_noise_collective.png) · [Contextual 피크 소실 그림](../eda/synth/figs/art_daily_small_noise_contextual.png)

| 정상 원천·주입 방식 | 라벨 구간 관측 수 | 학습 전체 백분위 범위 | 정상 블록 전체 백분위 범위 | 이음매에 추가된 최대 순간 변화 |
|---|---:|---:|---:|---:|
| NYC · 평일↔주말 교체 | 288 | 3.43–77.70 | 3.65–74.24 | 0 |
| 인공 일주기 · 낮 피크 소실 | 1,728 | 0.25–59.65 | 0.27–58.04 | 0 |

백분위는 시간대를 구분하지 않고 해당 값 이하의 관측이 차지하는 비율이다. 예를 들어 20백분위는 값의 20%가 그 값 이하다. 정상 블록 전체의 분포는 생성 이후 확인에만 사용했다. 두 범위의 관측 수는 혼합 사례와 연결부 양 끝까지 포함한다. [주입 시점별 백분위](../eda/synth/contextual_quantiles_20261209.csv)

### 탐지기 대조로 확인한 유형 타당성

시험 시계열 전체를 시점 순서대로 평가했다. 모든 탐지기의 임계값은 **미주입 검증 구간 점수의 99백분위**로 각 원천에서 한 번 정했다. 국소 점수는 절대 직전값 차분 $|x_t-x_{t-1}|$과 직전 $W$시점 평균에서의 절대 잔차다. 달력 점수는 $|x_t-M_t|$다. 구간 점수는 최근 $W$시점의 평균이 전체 학습 중앙값과 떨어진 거리(**수준**), 절대 차분 중앙값의 음수(**평탄**), 절대 차분 중앙값(**변동**), 절대 2차 차분 중앙값(**곡률**)이다. $W$는 두 시간으로 NYC에서 4시점, 인공 일주기에서 24시점이다. 각 칸은 **PR-AUC / Event Recall**이며, 난이도별 사례 3개에서 각각 계산한 뒤 산술평균했다. 사례당 실제 사건은 3개다. 같은 날짜가 여러 번 쓰여 이 평균의 사건 수를 독립 표본 수로 해석할 수 없다.

| 원천 · 주입 | 직전값 차분 | 이동평균 잔차 | 달력 중앙값 잔차 | 구간 수준 | 구간 평탄 | 구간 변동 | 구간 곡률 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NYC · Point | 0.546 / 1.000 | **1.000 / 1.000** | 1.000 / 1.000 | 0.005 / 0.000 | 0.002 / 0.000 | 0.008 / 0.000 | 0.008 / 0.000 |
| NYC · 수준 이동 | 0.146 / 0.667 | 0.160 / 0.556 | 0.689 / 1.000 | **0.281 / 0.556** | 0.020 / 0.111 | 0.141 / 0.444 | 0.118 / 0.444 |
| NYC · 진폭 축소 | 0.052 / 0.333 | 0.043 / 0.333 | 0.114 / 0.333 | 0.020 / 0.000 | **0.156 / 0.556** | 0.026 / 0.000 | 0.041 / 0.222 |
| NYC · 일주기 제거 | 0.044 / 0.222 | 0.045 / 0.111 | 0.275 / 0.556 | 0.016 / 0.000 | 0.026 / 0.000 | 0.041 / 0.111 | **0.229 / 0.667** |
| NYC · 분산 증가 | 0.580 / 1.000 | 0.215 / 0.778 | 0.491 / 1.000 | 0.020 / 0.000 | 0.013 / 0.000 | 0.541 / 1.000 | **0.669 / 1.000** |
| NYC · 평일↔주말 교체 | 0.053 / 0.000 | 0.059 / 0.000 | **0.508 / 1.000** | 0.083 / 0.000 | 0.044 / 0.000 | 0.052 / 0.000 | 0.049 / 0.000 |
| 인공 일주기 · Point | 0.567 / 1.000 | **1.000 / 1.000** | 1.000 / 1.000 | 0.022 / 0.111 | 0.010 / 0.000 | 0.003 / 0.000 | 0.004 / 0.000 |
| 인공 일주기 · 수준 이동 | 0.424 / 0.556 | 0.382 / 0.333 | 0.895 / 1.000 | **0.922 / 1.000** | 0.129 / 0.000 | 0.548 / 0.444 | 0.508 / 0.667 |
| 인공 일주기 · 진폭 축소 | 0.160 / 0.333 | 0.187 / 0.111 | 0.266 / 0.556 | 0.231 / 0.111 | **0.527 / 0.556** | 0.155 / 0.111 | 0.147 / 0.000 |
| 인공 일주기 · 일주기 제거 | 0.304 / 0.444 | 0.234 / 0.333 | **0.801 / 1.000** | 0.124 / 0.000 | 0.161 / 0.000 | 0.291 / 0.222 | 0.291 / 0.333 |
| 인공 일주기 · 분산 증가 | 0.375 / 0.667 | 0.222 / 0.000 | 0.401 / 0.667 | 0.242 / 0.222 | 0.147 / 0.111 | **0.549 / 0.667** | 0.504 / 0.667 |
| 인공 일주기 · 낮 피크 소실 | 0.380 / 0.000 | 0.367 / 0.000 | **0.943 / 1.000** | 0.334 / 0.000 | 0.421 / 0.444 | 0.388 / 0.000 | 0.364 / 0.000 |

NYC에서 요일을 뺀 시각 중앙값은 **0.120 / 0.000**, 요일을 복원하면 **0.508 / 1.000**이었다. 주입 전 시계열의 같은 평가 위치에서는 달력 점수가 **0.041 / 0.000**이었다. NYC에서는 같은 시각의 전형적인 주중·주말 활동 차이를 반영해야 이 주입을 찾아냈다. 인공 일주기에서는 달력 점수의 순위가 미주입 대조 **0.695**에서 **0.943**으로 개선됐지만 사건 재현율은 양쪽에서 **1.000**이었다. 사라진 피크의 시험 라벨이 42.86%를 차지하며, 12시간 창의 원래 고변동 시점에도 달력 알람이 있었다. 인공 일주기의 평탄 구간 점수도 사건의 44.4%를 잡았으므로 이 원천은 RQ3의 보조 대조로 사용한다. [사례별 점수·임계값·미주입 대조](../eda/synth/type_validity_20261209.csv)

Collective에서는 의도별 구간 통계가 수준 이동·진폭 축소·분산 증가의 PR-AUC를 두 원천 모두에서 높였다. 사건 재현율은 진폭 축소가 두 원천에서 개선됐고, 분산 증가는 두 원천에서 직전값 차분과 같았다. NYC 수준 이동은 PR-AUC가 0.146에서 0.281로 올랐지만 사건 재현율은 0.667에서 0.556으로 내려갔다. 인공 일주기의 `seasonal_removal`도 구간 점수의 우위가 확인된 사례에서 제외한다. 이 두 예외는 섞어서 평균을 내기보다 방식별 결과로 유지한다.

### 조정 과정

이전 NYC `phase_shift`는 직전값 차분으로 사건 재현율 1.000, `phase_value`는 0.778이었다. 다른 날의 실제 관측을 옮기고 1–2시간으로 연결한 뒤에도 NYC의 2시간 연결 초안은 구간 곡률 점수로 사건의 0.667을 찾았다. 경보가 시작 뒤 2–5번째 시점에 몰려 연결부 절대 2차 차분도 제한했다. 같은 시험 블록에서 새 후보를 생성한 결과 구간 곡률 경보도 사건에 겹치지 않았다. 이 진단은 같은 시험 원천을 다시 쓴 탐색 검증이며 독립 원천에 대한 재현은 별도 과제다. [변경 전 결과](../eda/synth/before/type_validity.csv)

| 개발 검증 후보 | 직전값 차분 | 이동평균 잔차 | 달력 중앙값 잔차 | 구간 곡률 |
|---|---:|---:|---:|---:|
| NYC 04:00부터 24시간, 양쪽 2시간 연결 | 0.054 / 0.333 | 0.045 / 0.000 | 0.408 / 1.000 | 0.085 / 0.333 |
| **NYC 00:00부터 12시간, 양쪽 2시간 연결** | 0.033 / 0.000 | 0.037 / 0.000 | 0.375 / 1.000 | 0.027 / 0.000 |
| 인공 일주기 08:00부터 12시간, 양쪽 2시간 연결 | 0.196 / 1.000 | 0.199 / 0.000 | 0.883 / 1.000 | 0.205 / 0.000 |
| **인공 일주기 08:00부터 12시간, 양쪽 1시간 연결** | 0.189 / 0.000 | 0.175 / 0.000 | 0.896 / 1.000 | 0.202 / 0.000 |

검증에서 NYC 시작 시각·길이·연결 조합 9개와 인공 일주기 조합 7개를 점검했다. 가능한 조합은 한 사건씩 12회 뽑아 점수를 비교했다. 최종 설정의 검증 시작 위치는 NYC 6개, 인공 일주기 1개였으므로 인공 원천의 반복 결과는 주로 야간 관측을 바꾼 결과다. Collective에서는 기존 계단형 수준 이동에 양쪽 연결을 넣고 지속적인 높은 수준을 만들도록 크기 범위를 조정했다. 진폭 축소는 계단형 시간대 성분 대신 해당 구간의 중앙값을 중심으로 변동을 줄였고, 분산 증가는 큰 자연 전이가 없는 구간에 지속적인 유계 잡음을 더하도록 변경했다. [검증 후보별 점수와 자리 없음 기록](../eda/synth/context_calibration_20261209.csv)

## 평가 도구 검증

| 지표 | 계산과 작은 예 |
|---|---|
| **VUS-PR** | 이상 경계 주변에 거리에 따라 줄어드는 부분 점수를 부여한 뒤 여러 완충 길이에서 정밀도–재현율 점수를 평균한다. 예를 들어 `vus_window=2`는 최대 완충 길이 인자를 2시점으로 둔다. 점수가 클수록 이상일 가능성이 높다고 본다. |
| **PR-AUC** | 이 보고서는 TAB·TSB-AD와 같은 Average Precision 정의를 쓴다. 이상 점수 순위에서 재현율 증가량마다 해당 정밀도를 합한다. 예를 들어 모든 이상이 정상보다 앞에 오면 1이다. |
| **Event Recall** | 실제 연속 이상 구간에 `score >= threshold`인 시점이 하나라도 있으면 사건 하나를 탐지한 것으로 센다. 두 사건 중 하나에만 알람이 겹치면 0.5다. |
| **FPR** | 정상 시점 중 알람이 울린 비율이다. 정상 5시점 중 1시점에 알람이 있으면 0.2다. |

공용 `.venv`에 공식 Python 패키지 `vus==0.0.7`을 설치했다. `vus.metrics.get_metrics(scores, labels, metric="vus", version="opt", slidingWindow=2, thre=250)["VUS_PR"]`를 호출한다. `thre=250`은 점수 임계값을 표집하는 수다. TSB-AD 내장 구현을 쓸 때는 `TSB_AD.evaluation.metrics.get_metrics(scores, labels, slidingWindow=2, pred=alerts, version="opt", thre=250)["VUS-PR"]`로 호출할 수 있다. `pred`는 이미 고정한 임계값으로 얻은 0/1 알람이며, 같이 반환되는 F1 계열까지 비교할 때 시험 라벨을 이용한 최적 임계값 선택을 막는다. 이번 실행은 공식 `vus`만 호출했다. 지표가 정의되지 않는 경우 `NaN`을 반환한다. 예를 들어 정상만 있는 시험 구간에서 FPR은 계산하고 VUS-PR·PR-AUC·Event Recall은 계산하지 않는다. [공식 VUS 사용법](https://github.com/TheDatumOrg/VUS#usage) · [TSB-AD 내장 지표 코드](https://github.com/TheDatumOrg/TSB-AD/blob/main/TSB_AD/evaluation/metrics.py) · [SECANT 지표 코드](../scripts/metrics.py)

### 점수 집계 방식 통제

이전 SECANT에서 학습 전 무작위 가중치 모델도 윈도우 평균을 쓰면 VUS-PR 0.388, 시점 오차로는 0.271이었다. 같은 예측 방식에 EWMA를 적용했을 때도 0.306에서 0.522로 변했다. EWMA는 오래된 오차의 비중을 지수적으로 줄이는 이동평균이다. 예를 들어 $z_t=0.2e_t+0.8z_{t-1}$이면 현재 오차를 20% 반영한다. 이 관찰을 바탕으로 탐지 방식과 점수 집계의 효과를 따로 추정한다. [이전 실험 교훈 3](../legacy/LESSONS.md)

| 독립적으로 고정할 항목 | 평가 규칙 |
|---|---|
| **모델 출력** | 예측 모델은 `t` 직전까지의 정보로 `t`를 예측하고, 복원 모델은 `t`에서 끝나는 과거 창을 복원한다. 둘 다 마지막 좌표의 제곱 오차 $e_t$를 시점 `t`에 기록하고, 미래 시점이 들어간 창은 사용하지 않는다. 오차 이외의 점수를 쓰는 비교 모델도 알람을 낼 수 있는 실제 시점에 정렬한다. |
| **집계 비교** | 같은 원점수에 시점 오차 $e_t$, 미래값을 참조하지 않는 길이 $W$의 창 평균 $\sum_{j=0}^{W-1}e_{t-j}/W$, 과거 점수로 갱신하는 EWMA를 각각 적용한다. 예를 들어 `W=12`이면 현 시점과 과거 11시점만 평균한다. 모델별 정식 비교는 같은 집계 열 안에서 하고, 집계 효과는 같은 모델 행 안에서 본다. |
| **시간과 임계값** | 원천별 시간 단위로 $W$, EWMA 길이, VUS 최대 완충 길이를 시험 전에 고정하고, 동일 시계열에서는 모든 모델·유형에 같은 설정을 적용한다. 학습에 필요한 앞쪽 구간을 제외한 뒤 모든 모델에 공통으로 점수가 존재하는 시점에서 비교한다. 알람 임계값은 모델·집계별 검증 정상 점수의 99백분위로 고정하고 시험에서는 유지한다. |
| **확인 실험** | 유형마다 모든 탐지 방식과 집계 조합을 실행하고, 점수를 집계한 단순 기준선과 무작위 가중치 대조군을 함께 평가한다. 사건 길이·강도별 결과와 원천별 표본 수를 공개한다. 혼합 주입에서 유형별 결과는 별도 사건 재현율로 계산하고, 시간 연속성이 필요한 VUS-PR은 원래 시험 순서에서 전체 라벨로 산출한다. |

### 실행 증거

```text
$ .venv/bin/python -I scripts/inject.py
nyc_taxi: source rows [0, 5839); 0 days 00:30:00; train/val/test=3503/876/1460
nyc_taxi: weekly cell counts [10, 11]; weekly cells used=336
art_daily_small_noise: source rows [0, 4032); 0 days 00:05:00; train/val/test=2419/605/1008
art_daily_small_noise: weekly cell counts [1, 2]; weekly cells used=0
art_daily_small_noise/peak_missing: 1728 values; train percentiles [0.25, 59.65]; clean-full percentiles [0.27, 58.04]
  difference: PR-AUC=0.380, Event Recall=0.000
  moving_average: PR-AUC=0.367, Event Recall=0.000
  calendar_median: PR-AUC=0.943, Event Recall=1.000
nyc_taxi/day_profile_swap: 288 values; train percentiles [3.43, 77.70]; clean-full percentiles [3.65, 74.24]
  difference: PR-AUC=0.053, Event Recall=0.000
  moving_average: PR-AUC=0.059, Event Recall=0.000
  calendar_median: PR-AUC=0.508, Event Recall=1.000
seed=20261209; cases=42; events=144
PASS: test-only placement, normal values unchanged, event labels, spike size, variance increase, contextual bounds, zero added boundary jumps and capped blend slopes and curvature, exact same-seed regeneration
```

```text
$ .venv/bin/python -I scripts/metrics.py --compare-legacy
vus==0.0.7; scikit-learn==1.9.1
partial {"VUS-PR": 0.6271053775432346, "PR-AUC": 0.6095238095238096, "Event Recall": 0.5, "FPR": 0.2}
perfect {"VUS-PR": 1.0, "PR-AUC": 1.0, "Event Recall": 1.0, "FPR": 0.0}
PASS: partial hit, perfect ranking, single-class inputs, invalid labels
legacy partial: max absolute difference=0
legacy disjoint: max absolute difference=0
legacy edges: max absolute difference=0
legacy nearby: max absolute difference=0
legacy ties: max absolute difference=0
legacy constant: max absolute difference=0
legacy perfect: max absolute difference=0
PASS: 28 legacy comparisons; max absolute difference=0
```

구현 검증에는 부분 적중, 완전한 순위, 정상만 또는 이상만 있는 경우, 이진이 아닌 라벨을 포함했다. 이식본 대조는 경계에 닿은 사건과 동점 등의 일곱 입력을 각각 최대 완충 길이 0·2·24·100에서 비교했다. 실제 지표 호출은 설치된 공식 구현으로 유지했다. 추가 난수 시드 0과 42로 생성한 84개 사례도 메모리에서 같은 주입 검증을 통과했다. [주입 로그](../eda/synth/inject.log) · [지표 로그](../eda/bench/metrics.log)

## SECANT 적용안

| 연구 질문 | 주 평가 | 공개 데이터에서 확인할 것 |
|---|---|---|
| **RQ1 Point** | 단일 스파이크에서 크기·위치별로 예측·복원·맥락 방식 모두 비교 | TAB `global` 중 정상 학습 시계열 91개에서 방향 재현 여부 |
| **RQ2 Collective** | 수준 이동, 진폭 축소, 일주기 성분 제거, 분산 증가에 대해 길이와 크기를 통제 | TAB `shapelet`·`seasonal`·`trend`를 각각 보고, 원천과 사건 길이의 편중을 확인 |
| **RQ3 Contextual** | NYC 요일 프로파일 교체를 중심으로 검증하고 인공 낮 피크 소실은 보조 대조로 사용 | TAB `contextual` 정상 학습 시계열 27개에서 방향 확인. 유형은 사건별 확정값 대신 시계열 분류로 해석 |
| **RQ4 결합·강건성** | 혼합 주입과 주입하지 않은 동일 시험 원본을 함께 사용해 유형별 적중과 정상 오경보 확인 | 독립 출처를 기준으로 NAB 운영 사례와 TSB-AD-U `Eva`를 비교. UCR은 단일 사건 위치 탐지 확인에 사용 |

주입의 장점은 종류·위치·길이·강도를 실험에서 통제하고, 동일 정상값 위에서 방법을 짝지어 비교할 수 있다는 점이다. 외부 사건의 원인이나 현실의 이상 발생 빈도를 검증하는 일은 공개 원본의 몫이다. 시험에는 쉬운 양의 스파이크, 원천 두 개, 일부 Collective 성능의 원천 의존성이 남아 있다. 위치와 `seed`를 바꾼 사례도 같은 원천을 공유하므로, 원천 단위로 묶어 평균과 편차를 보고한다. 실제 데이터와 주입 데이터의 점수는 각 조건에서 얻은 결과로 제시한다.
