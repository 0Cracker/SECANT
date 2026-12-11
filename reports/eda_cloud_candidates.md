# SECANT 운영 지표 데이터셋 후보

Microsoft Cloud Monitoring 실배포본 60개를 **RQ2 구간 이상 검증**에 추천한다. 시간순 test에서 결측이나 계열 끝에 맞닿지 않은 Collective 후보가 45건이다.  
AIOps 2018 결승 CSV 29개에서 같은 조건의 **Collective 89건**을 확보했다. RQ2와 RQ4의 구간 이상 검증에 사용할 수 있다.  
**RQ1과 RQ3의 유형별 비교에는 별도 검증 자료가 필요하다.** 같은 조건의 Point는 Microsoft 2건, AIOps 0건이다. 국소 검사 후 남은 Contextual test는 AIOps의 한 KPI에서 1건이다.

## 후보 비교

Point는 한두 시점의 극단값, Collective는 여러 시점의 수준·형태 변화, Contextual은 전체 분포와 국소 변화량을 보면 평범하지만 해당 시간대에는 드문 경우다. `EDA` 수치는 이번에 받은 파일에서 계산했다. 논문의 집계는 해당 버전에만 적용된다. `KPI`는 서비스 상태를 나타내는 운영 지표다. 예를 들어 분당 데이터베이스 요청 수가 KPI에 해당한다.

| 후보와 원출처 | 라이선스·접근 | 시계열 수 | 길이·관측 간격 | 라벨과 이상 비율 | 실제 운영 여부와 예상 유형 |
|---|---|---:|---|---|---|
| Microsoft Cloud Monitoring [공개 저장소](https://github.com/microsoft/cloud-monitoring-dataset) · [고정 배포 파일](https://github.com/microsoft/cloud-monitoring-dataset/tree/6a07a53c2fac495fb6831811df4c980d6c04bd10/data) | 저장소 MIT, 로그인 없이 다운로드 가능. 아카이브된 읽기 전용 저장소. [라이선스](https://github.com/microsoft/cloud-monitoring-dataset/blob/6a07a53c2fac495fb6831811df4c980d6c04bd10/LICENSE) | **CSV 60개** · README 67개 표기 | 168–20,160 관측, 7–258일. 1분 11개, 1시간 49개 | 전문가 기반 시점 라벨, **2.014%** (EDA) | Microsoft 운영 지표와 Windows 클라이언트 충돌률. 데이터베이스 요청·API 지연 등. Point 드묾, Collective 다수, Contextual 규칙 통과 0건. |
| Microsoft KDD 2019 사내 평가 데이터 [Ren 외 §5.1·표 1](https://arxiv.org/pdf/1906.03821#page=6) · [SR-CNN 코드](https://github.com/microsoft/anomalydetector) | **공개 배포본 없음.** 논문은 사내 수집이라고 명시한다. 코드 저장소의 샘플에 라벨 열이 없다. [샘플 CSV](https://github.com/microsoft/anomalydetector/blob/a3260ea0ddfb868986b924a245e003a97143f9df/samples/sample.csv) | 372개 | 66,132 관측 합계 · 1일 간격 | 고객·편집자 수기 시점 라벨, 2.83% (논문) | 실제 매출·활성 사용자·페이지 조회. 유형별 근거 미확인. 공개 Cloud Monitoring과 중복 여부 미확인. |
| AIOps Challenge 2018 KPI / IOPS [공식 배포](https://github.com/NetManAIOps/KPI-Anomaly-Detection) · [대회 데이터 설명](https://arxiv.org/html/2208.03938#S3) | 저장소 MIT. 예선과 결승의 별도 파일 제공. 결승 학습 CSV는 로그인 없이 다운로드 가능. [라이선스](https://github.com/NetManAIOps/KPI-Anomaly-Detection/blob/d06bda15d511d930cbf4e6a6de14bd94d790f0f2/LICENSE) | SR-CNN 논문의 KPI 집계 58개. 결승 학습 CSV 29개 | CSV 8,784–146,255 관측, 간격 1분 22개·5분 7개 | 운영 엔지니어 시점 라벨. 58개 2.26% (논문), **29개 2.648%** (EDA) | 인터넷 기업 실제 운영 KPI. 연속 급등·급락과 시간대 기준 이탈이 확인됨. 짧은 극단값은 결측에 의한 사건 절단과 구분해야 함. |
| WSD, Zhang 외 [원 논문 §IV.A·표 I](https://netman.aiops.org/wp-content/uploads/2026/05/2022%E5%BC%A0%E5%9C%A3%E6%9E%97.pdf#page=8) · [실측 CSV](https://github.com/alumik/AnoTransfer-data/tree/main/real-world) | 로그인 없는 CSV 접근 확인. 저장소에 명시적 라이선스 파일이 없어 재배포 조건 미확인. 별도 `synthetic/` 폴더가 있음. | 실측 CSV 210개. TSB-AD-U 선별판 111개 | 원본 평균 36,471 관측, 1분 간격, 결측 0.86% (논문). 선별판 평균 17,444.5 관측 | 엔지니어의 `label` 시점 라벨. 원본 1.58% (논문), 선별판 0.6%. [TSB-AD 표 2](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf#page=19) | Baidu·Sogou·eBay 웹 서비스 KPI. 선별판에 구간 이상이 있으며, 원본 Point·Contextual 수와 IOPS와의 시계열 중복은 미확인. |
| Yahoo S5 Webscope [Yahoo 공식 데이터 카드](https://huggingface.co/datasets/YahooResearch/ydata-labeled-time-series-anomalies-v1_0) · [원 공개 공지](https://yahooresearch.tumblr.com/post/114590420346/a-benchmark-dataset-for-time-series-anomaly) | 기존 Webscope 주소 DNS 조회 실패. 현 YahooResearch 배포처에서 Hugging Face 로그인, 정보 공유 및 약관 동의 필요. 비상업 연구용, 원자료 공유 제한. [Yahoo 이용약관](https://huggingface.co/datasets/YahooResearch/ydata-labeled-time-series-anomalies-v1_0/blob/main/LICENSE.md) | 총 367개 (SR-CNN 논문) | 572,966 관측 합계, 1시간 | 시점 라벨, 전체 0.68% (논문). A1 단독 비율 미확인 | 실제 서비스 트래픽은 A1. 사람 라벨의 일관성 한계가 공식 카드에 명시됨. A2·A3는 합성 극단값, A4는 합성 변화점 포함. A1의 3유형 건수 미확인. |
| NEK, Network Equipment KPI [원 논문](https://arxiv.org/abs/2402.10802) · [공식 저장소](https://github.com/CSTCloudOps/Dataset-for-TSAD/tree/main/NEK) | 공개 NPY 배열 파일, 저장소 GPL-3.0. 별도 데이터 약관 미확인. [저장소 라이선스](https://github.com/CSTCloudOps/Dataset-for-TSAD/blob/main/LICENSE) | 메타데이터 48개, TSB-AD-U 선별판 9개 | 원본 메타데이터 전부 1시간. 길이 평균 1,073 관측 (선별판) | 시점별 train/test 라벨. 원본 시계열별 이상률 3.402–44.035% 범위 (`info.json`), 선별판 8.0% (TSB-AD 표 2) | 실제 네트워크 장비, 운영 전문가 라벨. 선별판에 Point·구간 사례가 있고 Contextual 사례 수는 미확인. 1시간 간격으로 분 단위 변화는 평가하기 어렵다. |
| SMD, Server Machine Dataset [공식 데이터](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset) · [OmniAnomaly 설명](https://github.com/NetManAIOps/OmniAnomaly#dataset) | 로그인 없이 공개, 데이터 디렉터리에 [MIT](https://github.com/NetManAIOps/OmniAnomaly/blob/master/ServerMachineDataset/LICENSE) | 서버 28대 × 측정 채널 38개 | 5주·1분, 전체 train 708,405 / test 708,420 시점 | test 장비 단위 이진 라벨, 4.16%. 사건별 관련 채널 목록 별도 제공 | 대형 인터넷 기업 운영 지표. 관련 채널 목록으로 단변량화 가능. 장비 전체 라벨을 채널에 복제하면 무관한 채널까지 이상으로 표시된다. 3유형 구분 미확인. |

TSB-AD-U의 전체 공식 목록에서 IOPS 17개, WSD 111개, Yahoo 259개, NEK 9개, SMD 채널 38개를 확인했다. Microsoft Cloud Monitoring과 논문의 사내 Microsoft 데이터는 TSB-AD-U/M 목록에 없다. TSB-UAD의 2022년 공개 목록에는 IOPS·Yahoo·SMD가 있고 Microsoft·WSD·NEK는 없다. TSB-UAD Public v2는 README에 합계만 공개되어 Microsoft 수록 여부를 확인하지 못했다. 서버가 ZIP 파일 목록만 확인하는 HTTP 범위 요청을 처리하지 못했으며, 계정이 필요한 Yahoo 원본과 해당 벤치마크 미러는 내려받지 않았다. TSB-AD의 Apache 2.0 표기는 전처리·선별 범위이며 각 원자료 조건을 확인해야 한다. [TSB-AD 파일 목록](https://github.com/thedatumorg/TSB-AD/tree/main/Datasets/File_List), [TSB-AD 배포 조건](https://github.com/thedatumorg/TSB-AD#dataset), [TSB-UAD 2022 표 1](https://www.vldb.org/pvldb/vol15/p1697-paparrizos.pdf#page=5), [TSB-UAD Public v2 공지](https://github.com/thedatumorg/TSB-UAD#dataset)

## 다운로드 자료 EDA

[이전 실험 기록](../legacy/LESSONS.md)의 NAB CPU 선택본은 test 이상 구간이 10개였고, 평가 라벨 구간이 135–1,499 시점(11시간–5일)이었다. 일부 라벨은 그래프에서도 구분하기 어려웠다. 이번 분석은 시점 라벨로 사건 폭을 좁히고, test 유형별 사례 수와 결측으로 잘린 사건 수를 확인했다. 이전 실험의 test 비중은 40%, 이번 EDA는 20%이므로 사건 수 비교는 자료의 평가 가능 규모를 가늠하는 데 사용한다.

Microsoft는 고정 커밋에 있는 CSV 60개를 모두 읽었다. 저장소 설명과 GitHub 트리의 차이로 생긴 7개는 분석할 파일이 없다. 9개 폴더 중 Windows 충돌률 두 그룹에 19개 시계열이 있고 나머지 41개는 서비스 운영·비즈니스 지표다. AIOps는 대회의 결승 학습 ZIP에 포함된 익명 KPI ID 29개 전부를 읽었다. 58개는 SR-CNN 논문의 실험 집계이며, 대회 주최 측 데이터 설명의 `Dataset A`는 27개 KPI로 집계한다. 이번 수치는 결승 CSV의 29개 계열 범위다. 원래 대회 학습 파일 안에서 아래의 새 시간순 분할을 했다. 예선 파일과 별도 결승 정답 HDF의 데이터가 이 집계에 포함되지 않는다. HDF는 여러 배열을 묶는 바이너리 파일 형식이다. [SR-CNN 표 1](https://arxiv.org/pdf/1906.03821#page=6), [대회 자료 §3.2](https://arxiv.org/html/2208.03938#S3.SS2)

| 관측·사건 | Microsoft Cloud Monitoring | AIOps 결승 CSV |
|---|---:|---:|
| 시계열 / 이상 라벨이 없는 시계열 | 60 / 6 | 29 / 0 |
| 총 관측 시점 / 이상 시점 | 225,204 / 4,535 | 3,004,066 / 79,554 |
| 길이 중앙값, 관측 시점 / 일 | 720 / 30.00일 | 128,872 / 91.52일 |
| 원본 결측·비유한 값 / 중복 행 | 42 / 241 | 0 / 0 |
| 원래 간격에 맞춰 세었을 때 빠진 시점 | 40 (0.018%) | 69,501 (2.261%) |
| 이상 사건 전체 / 시계열별 중앙값 | 299 / 3 | 2,780 / 50 |
| 사건 길이 중앙값 / 90백분위 / 최대, 시점 | 5 / 19 / 1,092 | 5 / 38 / 6,648 |
| 사건 지속시간 중앙값 / 90백분위 / 최대 | 300분 / 960분 / 7,260분 | 6분 / 39분 / 6,648분 |
| 결측 시점에 맞닿은 사건 / 계열 양 끝에 닿은 사건 | 0 / 5 | 1,804 / 0 |

시간축을 정렬한 뒤 중복 시각의 값은 중앙값, 이진 라벨은 최댓값으로 통합했다. 행 사이 최빈 시간차를 관측 간격으로 사용하고, 시간차가 간격의 정수배일 때만 빠진 칸을 셌다. 양쪽 시점 라벨이 모두 1이고 행이 관측 간격만큼 떨어졌을 때 한 사건으로 이어 붙였다. 지속시간은 `시점 수 × 관측 간격`이다. 결측에 걸친 사건이 실제로 어디서 시작·종료했는지 알 수 없으므로 인접 결측을 별도로 표시했다. 사건 수는 관측 가능한 라벨 구간의 수이며 서비스 장애의 독립 발생 횟수는 확인할 수 없다.

### 주기성·추세·변동성

ACF는 정해진 시차만큼 떨어진 두 관측의 자기상관이다. 예를 들어 하루 ACF가 0.8이면 오늘과 어제 같은 시각의 값이 비슷한 방향으로 움직이는 경향이 크다. 정상으로 라벨링된 유한 값 중 정확히 하루 또는 한 주 떨어진 쌍을 비교했다. STL은 시계열을 추세·계절성·남은 변동으로 분해한다. 계절성 강도 0.8은 분해된 계절 성분을 빼면 남아 있는 변동이 크게 줄었음을 뜻한다. STL은 시간별 정상 중앙값으로 계산했다. 최소 세 주기, 정상 관측이 있는 시간 칸 비율 75% 이상, 최장 공백 한 주기 이하를 요구했다. 그때만 빈 시간 칸을 선형 보간하고 강도 계산에는 원래 관측이 있던 칸을 사용했다. 추세는 주당 선형 기울기를 정상 표준편차로 나눈 값과 설명력 R²를 기록했다. 변동성은 연속 정상 관측 간 절대 차이의 중앙값을 강건한 정상 척도로 나눈 값이다.

| 특성 | Microsoft 중앙값 (계산 가능 수) | AIOps 중앙값 (계산 가능 수) |
|---|---:|---:|
| 하루 / 한 주 ACF | 0.495 (60) / 0.263 (49) | 0.767 (29) / 0.719 (29) |
| 하루 / 한 주 STL 계절성 강도 | 0.440 (53) / 0.284 (46) | 0.763 (17) / 0.629 (29) |
| 정상 표준편차로 표준화한 주당 기울기 / 추세 R² | −0.022 / 0.026 (각 59) | −0.013 / 0.043 (각 29) |
| 변동성 중앙값 / 시계열 간 사분위 범위 | 0.250 / 0.121–0.506 | 0.164 / 0.082–0.241 |
| 분류에 일간 / 주간 맥락을 채택한 시계열 | 21 / 8 | 17 / 7 |

AIOps는 일간과 주간 신호가 더 강하다. 일간 STL 계산이 불가능했던 12개는 하루를 넘는 무정상 관측 공백을 보간하지 않는 조건에 걸렸다. Microsoft는 유한 정상 관측의 자기상관을 만들 수 있는 최소 두 주를 충족하지 못하거나 비교 가능한 값이 부족한 계열에서 주간 ACF가 비어 있다. 추세·계절성 분포의 전체 분위수와 계산 가능한 시계열 수는 [Microsoft 자동 표](../eda/microsoft_cloud/summary.md), [AIOps 자동 표](../eda/aiops_kpi/summary.md)에 있다.

### 시간순 분할과 정상 학습 구간

각 계열의 전체 경과 시간 중 앞 60%를 train, 다음 20%를 validation, 마지막 20%를 test로 사용했다. 경계를 걸친 사건은 분할별 유형 표에서 별도 집계했다. 이 기준을 적용하면 결측 구간은 학습 관측으로 채워지지 않는다. 아래 이상률의 분모는 각 분할에서 관측된 시점이다.

| 정상 학습과 평가 | Microsoft | AIOps |
|---|---:|---:|
| train 이상 시점 / 전체 / 비율 | 3,096 / 135,116 / 2.291% | 30,265 / 1,800,796 / 1.681% |
| validation 이상 시점 / 전체 / 비율 | 863 / 45,047 / 1.916% | 41,541 / 602,896 / 6.890% |
| test 이상 시점 / 전체 / 비율 | 576 / 45,041 / 1.279% | 7,748 / 600,374 / 1.291% |
| 전체 train에 이상 라벨이 없는 시계열 | 11 / 60 | 0 / 29 |
| train 최장 정상 연속 구간 중앙값 | 10.77일 | 1.41일 |
| train에서 정상 연속 1일 / 7일 이상인 시계열 | 60 / 40 | 19 / 2 |
| train의 겹치지 않는 정상 24시간 창 | 1,051 | 335 |
| validation / test에 이상 라벨이 있는 시계열 | 21 / 29 | 27 / 26 |
| 분할 경계를 걸치는 사건 | 4 | 4 |

두 자료 모두 train에서 라벨 0인 유한 관측으로 정상 학습 창을 확보할 수 있다. 실제 모델에는 결측·이상 라벨을 건너 이어진 창을 넣지 않고, AIOps에서 연속 7일이 필요한 모델은 유효 학습 계열 수가 2개인 점을 반영해야 한다. 시간대별 정상 관측을 모아 만든 주기 기준은 끊기지 않는 7일 블록 여러 개가 필요한 모델과 데이터 요건이 다르다.

## 유형 분류와 육안 검수

### 자동 규칙

사건의 시작과 끝은 원본 시점 라벨이 정한다. 유형은 정상으로 라벨링된 유한 관측에서 다음 규칙을 순서대로 적용해 붙였다. 전역 정상 범위는 정상의 1–99백분위다. 강건한 척도는 중앙값에서 벗어난 절대 차이의 중앙값을 1.4826배 한 수치이며 0에 가까우면 10–90백분위 폭을 이용한다. 예를 들어 정상 중앙값이 10이고 척도가 2라면 18은 중앙값에서 4척도 떨어져 있다.

| 순서 | 유형 | 자동 판단 기준 | 예시 |
|---:|---|---|---|
| 1 | Point | 1–2시점이고 하나 이상의 값이 전역 범위 밖이며 정상 중앙값에서 4척도 이상 이탈 | API 지연이 한 번 솟고 복귀 |
| 2 | Contextual | 전역 정상 범위 안에서 사건 시점의 3분의 2 이상이 같은 시간대 기준에서 같은 방향으로 3척도 이상 이탈. 아래 국소 검사도 통과 | 평소 야간에 흔한 요청량이 경계의 뚜렷한 점프 없이 이어져, 낮 시간대에 기대하는 상승이 사라짐 |
| 3 | Collective | 3시점 이상이며 사건의 3분의 2 이상이 인접 정상 중앙값에서 같은 방향으로 3척도 이상 이탈. 또는 4시점 이상이며 구간 내부 연속 차이의 중앙값이 인접 정상 차이의 3배 이상 | 평탄한 지표에서 높은 수준이 수십 분 지속되거나 급등·복귀가 반복됨 |
| 4 | Unclear | 어느 규칙도 성립하지 않거나, 사건 값이 결측이거나 전체 정상 참조에 필요한 30관측이 없음 | 세 시점 라벨 중 가운데만 크게 튀는 경우 |

시간대 기준은 UTC로 맞춘 15분 단위 또는 원래 간격이 더 큰 경우 관측 간격 단위로 계산했다. 시간대 표기가 없는 원본은 UTC로 간주했으며 실제 서비스 현지 시각은 미확인이다. 시간대마다 최소 다섯 주기의 정상 중앙값이 필요하다. 후보 주기는 ACF 0.20 이상, 정상 관측의 75% 이상에 적용할 수 있는 시간대 기준, 전역 정상 중앙값 대비 평균 절대오차 개선 15% 이상을 충족해야 한다. 큰 오차가 비교를 지배하지 않게 오차를 전역 정상 척도 8배로 제한했다. 주간 기준은 일간보다 개선 폭이 5%p를 넘을 때 우선 적용했다.

국소 검사는 사건 양쪽에 정상 관측을 한 개 이상씩, 합계 여덟 개 이상 확보한 뒤 적용했다. 탐색 반경은 사건 길이의 4배이며 최소 12관측 간격과 최대 하루를 적용했다. 국소 잔차는 사건값과 주변 정상 중앙값의 차이다. 사건의 3분의 2 이상에서 절대 잔차가 국소 강건 척도 3배 미만이어야 한다. 국소 척도의 하한은 전역 척도의 5%다. 이어 사건 바로 앞뒤의 정상 관측과 사건 사이의 절대 차이를 구하고, 두 값 모두 주변의 연속 정상 차분 99백분위 이하여야 한다. 절대 차분은 인접한 두 값의 변화량으로, 예를 들어 2.0에서 2.8로 변하면 0.8이다. 차분 표본을 최소 6개 요구했고 사건 앞뒤에 결측·계열 경계가 있거나 필요한 정상 관측이 부족하면 통과시키지 않았다. 탈락 후보에는 기존 Point·Collective 기준을 적용하고 해당하는 유형이 없으면 `Unclear`로 기록했다. Collective 검사의 주변 참조도 동일하며, 변동형 검사는 연속 정상 차이가 6개 이상일 때 적용했다.

두 국소 검사는 짧은 수준 이동과 경계 점프를 걸러낸다. 사건 안의 연속 패턴을 보는 국소 탐지기는 일부 통과 후보도 찾을 수 있다. 이 분류는 전체 기간의 라벨 0 관측을 이용하는 사후 탐색이다. 실제 탐지 모델의 기준은 train에서 학습하고 validation에서 확정해야 한다.

### 국소 검사 전후 사례 수

| 데이터셋 | 유형 | 전체 전 → 후 | test 전 → 후 | 결측·계열 경계에 닿지 않는 test 전 → 후 |
|---|---|---:|---:|---:|
| Microsoft | Point | 7 → 7 | 2 → 2 | 2 → 2 |
| Microsoft | Collective | 183 → 183 | 45 → 45 | 45 → 45 |
| Microsoft | Contextual | 0 → 0 | 0 → 0 | 0 → 0 |
| Microsoft | Unclear | 109 → 109 | 18 → 18 | 13 → 13 |
| AIOps | Point | 644 → 644 | 11 → 11 | 0 → 0 |
| AIOps | Collective | 716 → 767 | 143 → 152 | 80 → 89 |
| AIOps | Contextual | **84 → 7** | **11 → 1** | **10 → 1** |
| AIOps | Unclear | 1,336 → 1,362 | 300 → 301 | 111 → 111 |

AIOps에서 탈락한 77건은 Collective 51건과 Unclear 26건으로 재분류됐다. 검사 기록의 첫 탈락 사유는 국소 수준 이탈 49건, 정상 이웃 또는 차분 근거 부족 27건, 국소 수준 검사만 통과하고 경계 점프가 큰 사례 1건이다. 지적된 `431a8542…:127`은 국소 범위에 들어간 시점이 0%였다. 시작과 종료 점프도 각각 0.875, 0.500으로 주변 정상 차분의 99백분위 0.3125를 넘었다. 재생성한 대표 그림의 01번에 Collective로 표시된다. [재분류 그림](../eda/aiops_kpi/selected_examples_01.png)

AIOps Contextual 후보는 전체 8개 KPI에서 1개로 줄었다. 기존 `431a8542…`에 몰렸던 전체 42건과 결측·계열 경계에 닿지 않는 test 8건은 모두 탈락했다. 남은 7건은 전부 `da10a69f…`에 속하며 train 5건, validation 1건, test 1건이다. Microsoft는 검사 전후 모두 0건이다. [KPI별 전후 집계](../eda/aiops_kpi/summary.md)

Microsoft의 Windows 충돌률을 제외한 41개 계열에는 총 149건이 있다. 여기서 test Collective는 14건, Point는 MongoDB 요청률 1건이다. AIOps Point 644건 중 580건이 `a07ac296-…` 하나에 몰리고 574건은 사건 전체에서 0이다. 이들 0의 원인은 공개 라벨만으로 판별할 수 없다.

NAB `nyc_taxi`의 검수된 5개 evidence 구간 밖을 정상 참조로 써서 Contextual 3건에 같은 국소 검사만 적용했다. 추수감사절(w02)과 크리스마스(w03)는 통과했고 새해(w04)는 시작 점프 8,001이 정상 차분 99백분위 2,795.220을 넘어 탈락했다. [NAB evidence 목록](../eda/nab/windows.csv)

### 무작위 표본 검수

고정 난수 시드 `20261209`로 각 원자료의 사건 모집단에서 유형 비율을 강제하지 않고 20건씩 비복원 추출했다. 샘플마다 원 관측과 원 라벨, 시간대 중앙값과 허용 범위를 한 그림에서 비교했다. 같은 분석자가 자동 유형을 본 상태에서 판독했으므로 유형 정확도의 독립 검증 수치로 사용하지 않는다. 규칙과 그림의 불일치 및 판단 보류 사유를 행별로 기록했다.

| 자료 | 규칙을 지지 | 판단 보류 | 시각적 유형 불일치 | 검수 사례 |
|---|---:|---:|---:|---|
| Microsoft | 7 | 6 | 7 | 표본 01은 네 시점 연속 라벨에 실제로는 한 번 큰 급등이 있어 Collective의 변동 규칙이 과하게 적용됐다. 표본 02는 Unclear지만 약 30시간 높은 수준이 이어졌다. |
| AIOps | 4 | 15 | 1 | 표본 10은 시간대 기대보다 낮고 국소의 평평한 저수준도 보여 판단을 보류했다. 표본 17과 20은 결측 사이의 0으로만 관측돼 사건 길이와 독립성을 판별하기 어렵다. |

| 자료 | 무작위 20건 그림 | 사례별 판정 | test에서 선별한 추가 예시 |
|---|---|---|---|
| Microsoft | [1–5](../eda/microsoft_cloud/review_01.png) · [6–10](../eda/microsoft_cloud/review_02.png) · [11–15](../eda/microsoft_cloud/review_03.png) · [16–20](../eda/microsoft_cloud/review_04.png) | [판정 CSV](../eda/microsoft_cloud/visual_review.csv) | [Collective·Point](../eda/microsoft_cloud/selected_examples_01.png) |
| AIOps | [1–5](../eda/aiops_kpi/review_01.png) · [6–10](../eda/aiops_kpi/review_02.png) · [11–15](../eda/aiops_kpi/review_03.png) · [16–20](../eda/aiops_kpi/review_04.png) | [판정 CSV](../eda/aiops_kpi/visual_review.csv) | [Collective·Contextual](../eda/aiops_kpi/selected_examples_01.png) |

### 남은 Contextual 전수 검수

| 자료 | 후보 | 유형 지지 | 판단 보류 | 유형 불일치 | 근거 |
|---|---:|---:|---:|---:|---|
| Microsoft | 0 | 0 | 0 | 0 | 검수 대상 없음. [판정 CSV](../eda/microsoft_cloud/contextual_visual_review.csv) |
| AIOps | 7 | 4 | 3 | 0 | 4건은 저활동 수준이 낮 시간대까지 이어져 기대되는 봉우리가 사라졌다. 여기에는 test 1건(`da10a69f…:49`)이 포함된다. 나머지 3건은 26–28분짜리 저수준 구간으로, 국소 구간 통계로 탐지할 가능성이 있어 보류했다. [그림 1–5](../eda/aiops_kpi/contextual_review_01.png) · [그림 6–7](../eda/aiops_kpi/contextual_review_02.png) · [판정 CSV](../eda/aiops_kpi/contextual_visual_review.csv) |

## 선정 체크리스트

| SECANT 기준 | Microsoft | AIOps |
|---|---|---|
| 1. 세 이상 유형 평가 사례 | **부분** · Collective test 45건, Point 2건, Contextual 0건 | **부분** · 결측·계열 경계와 떨어진 Collective test 89건, Contextual 1건, Point 0건 |
| 2. 정상 학습 데이터 길이 | **충족** · 모든 계열에 1일 이상 연속 정상 구간, 40개에 7일 이상 | **부분** · 중앙 시간축 91.52일이며 정상 24시간 창 335개. 주간 연속 정상은 2개 계열에서 확보 |
| 3. 독립적인 사건 수 | **부분** · 299개 원 라벨 사건, test Collective 24개 계열에 분포. 같은 장애의 동시 발생 여부를 가릴 ID가 없음 | **부분** · 2,780건 중 1,804건이 결측 인접. 남은 Contextual 7건이 모두 같은 KPI에 집중 |
| 4. 시간순 train/val/test | **충족** · 시간축 60/20/20 분할 가능, test 29개 계열에서 이상 관측. 경계 사건 4건 | **충족** · 같은 분할에서 test 26개 계열 이상 관측. 모든 train에 이상이 섞여 정상 창 선별 필요 |
| 5. 라벨 신뢰성과 유형 구분 | **부분** · 전문가 시점 라벨로 NAB의 넓은 평가 구간 문제는 줄지만, 20건 중 7건은 자동 유형과 시각적 유형이 달랐다 | **부분** · 엔지니어의 시점 라벨이며 유형 태그는 없다. Contextual 후보 7건 중 3건은 국소 탐지 가능성 때문에 육안 판정 보류 |
| 6. 다양한 시계열 특성과 분포 | **충족** · 요청량·지연·충돌률 등 9개 폴더, 일간 ACF가 −0.007–0.961 | **충족** · 두 관측 간격과 서로 다른 추세, 주간 STL 강도 0.000–0.980 |
| 7. 실험 규모와 계산 비용 | **충족** · 약 22.5만 관측, 로컬 CPU에서 표·그림 생성 약 4초 | **충족** · 약 300만 관측, 로컬 CPU에서 표·그림 생성 약 5초. 모델 학습 시간은 미측정이며 공통 창·모델 규모로 통제 가능 |

## 추천

| 연구 질문 | 운영 자료의 역할 | 평가에서 확인할 범위 |
|---|---|---|
| RQ1 예측 기반 Point | Microsoft의 `app1-01:6`, `machine-01:23`을 사례 점검용으로 사용 | 통계 비교의 중심은 유형이 명시된 별도 검증 자료로 둔다. AIOps의 결측 인접 극단값은 별도의 결측 상황 평가로 남긴다. |
| RQ2 복원 기반 Collective | Microsoft 공개본을 운영 검증 자료로 사용하고 AIOps에서 반복 | NAB의 이전 test 10건보다 구간 후보를 늘린다. 특히 4시점짜리 단일 피크가 구간 변동으로 잡힌 사례는 사람이 검토한다. |
| RQ3 계절 기준 Contextual | AIOps의 `da10a69f…:49`와 NAB 택시의 통과 구간을 사례 점검용으로 사용 | 여러 독립 시계열에 걸친 정량 비교에는 별도 검증 자료가 필요하다. 국소 기준과 계절 기준의 점수를 함께 확인한다. |
| RQ4 결합과 분포 변화 | Microsoft와 AIOps에서 구간 이상 중심으로 모델을 각각 비교 | 자료 내부 및 결측 제외 결과를 함께 보고한다. 전체 유형의 결합 효과에는 RQ1과 RQ3 평가 자료도 필요하다. 모든 방식에 동일한 시점 점수 집계 규칙과 동일한 시간 기준 분할을 적용한다. |

### 재현 명령

입력 ZIP 두 개를 고정 커밋에서 받았으며, 데이터 폴더 안의 코드는 실행하지 않는다. 아래 명령은 `secant` 루트에서 기존 `.venv`를 사용한다. `-I`는 Python을 격리 모드로 실행해 현재 환경의 사용자 경로에 있는 모듈이 분석에 끼어드는 것을 막는다. `series.csv`, `events.csv`, 전후 비교가 포함된 `summary.md`, 표본 CSV와 그림을 재생성한다. 육안 판정 CSV는 각 표본의 ID와 유형이 재실행 결과와 일치하는지 검사하는 데 사용한다. `--nab-local-check`는 기존 NAB 파일을 읽고 택시 evidence 3건의 검사 결과를 터미널에 출력한다.

두 ZIP의 무결성 검사와 수정한 분석의 재실행을 통과했다. `shasum -a 256`으로 두 자료의 재실행 전후 CSV·Markdown·PNG가 동일함을 확인했고, NAB 택시 검사 전후 입력 CSV 두 개의 해시도 같았다. 보고서의 유형별 전후 집계를 사건 CSV와 대조했고 `431a8542…:127`이 Collective로 재판정됐음을 확인했다.

| 입력 원본 | SHA-256 |
|---|---|
| [Microsoft ZIP](../data/microsoft_cloud/microsoft_cloud.zip) | `f5667d2c45f806929e8a179edb07d48e43d24794244f4c95e527f4fd42c31489` |
| [AIOps 결승 학습 ZIP](../data/aiops_kpi/phase2_train.csv.zip) | `5611dec5c912353427ac28f6c6481126a485b1229d0ca9692dc3462aa9116081` |

```sh
cd /Users/cracker/Developer/DNN/secant
.venv/bin/python -I scripts/eda_microsoft_cloud.py
.venv/bin/python -I scripts/eda_aiops_kpi.py
.venv/bin/python -I scripts/eda_microsoft_cloud.py --nab-local-check
```
