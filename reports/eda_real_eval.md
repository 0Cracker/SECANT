# SECANT 실제 운영 데이터 평가셋

NAB 23개와 Microsoft Cloud Monitoring 17개를 고정했다. test에 완전히 포함된 사건은 89건이다.  
**Collective 52건**은 합산 건수 기준 30건을 넘는다. 같은 데이터셋에서 겹친 시각을 묶으면 30건이며, 계열 끝 사건도 빼면 29건이다.  
**Point 21건·Contextual 4건**은 실제 데이터에서 사례로 분석한다. 유형별 정량 주 평가는 인공 주입 데이터에서 수행한다.

## 선정 계열

Point는 한두 관측의 급등락, Collective는 여러 관측에서 이어지는 구간 변화, Contextual은 평범한 값이 반복 시간대에 어긋나는 상황이다. 예를 들어 연휴에 같은 요일·시각보다 적은 택시 승차량은 Contextual 후보다. `Unclear`는 유형 판단을 보류한 원 라벨 사건이다. 각 행의 사건 수는 test에 온전히 들어간 원 라벨 구간을 기준으로 한다. Microsoft 도메인명과 NAB 폴더명은 원천 CSV 경로의 일부다. [전체 선정·탈락 기록](../eda/real_eval/selection.csv), [행별 집계](../eda/real_eval/summary.csv)

| 원천 | 계열 파일명 (`.csv` 생략) | 간격(분) | train | val | test | Point | Collective | Contextual | Unclear |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NAB `realAWSCloudwatch` | `ec2_cpu_utilization_24ae8d` | 5 | 2,419 | 806 | 807 | 2 | 0 | 0 | 0 |
| NAB `realAWSCloudwatch` | `ec2_cpu_utilization_53ea38` | 5 | 1,116 | 280 | 2,636 | 0 | 2 | 0 | 0 |
| NAB `realAWSCloudwatch` | `ec2_cpu_utilization_5f5533` | 5 | 936 | 235 | 2,861 | 1 | 1 | 0 | 0 |
| NAB `realAWSCloudwatch` | `ec2_cpu_utilization_77c1ca` | 5 | 1,412 | 353 | 2,267 | 0 | 0 | 0 | 1 |
| NAB `realAWSCloudwatch` | `ec2_cpu_utilization_825cc2` | 5 | 1,220 | 306 | 2,506 | 0 | 0 | 0 | 1 |
| NAB `realAWSCloudwatch` | `ec2_cpu_utilization_ac20cd` | 5 | 2,419 | 806 | 807 | 0 | 1 | 0 | 0 |
| NAB `realAWSCloudwatch` | `ec2_cpu_utilization_c6585a` | 5 | 2,419 | 806 | 807 | 0 | 0 | 0 | 0 |
| NAB `realAWSCloudwatch` | `ec2_cpu_utilization_fe7f93` | 5 | 558 | 140 | 3,334 | 0 | 2 | 0 | 1 |
| NAB `realAWSCloudwatch` | `ec2_disk_write_bytes_1ef3de` | 5 | 1,919 | 469 | 2,331 | 0 | 1 | 0 | 0 |
| NAB `realAWSCloudwatch` | `ec2_disk_write_bytes_c0d644` | 5 | 1,435 | 359 | 2,238 | 0 | 1 | 0 | 2 |
| NAB `realAWSCloudwatch` | `ec2_network_in_257a54` | 5 | 1,149 | 288 | 2,595 | 0 | 1 | 0 | 0 |
| NAB `realAWSCloudwatch` | `ec2_network_in_5abac7` | 5 | 1,992 | 487 | 2,240 | 1 | 1 | 0 | 0 |
| NAB `realAWSCloudwatch` | `elb_request_count_8c0756` | 5 | 546 | 137 | 3,349 | 0 | 2 | 0 | 0 |
| NAB `realAWSCloudwatch` | `grok_asg_anomaly` | 5 | 941 | 236 | 3,444 | 1 | 2 | 0 | 0 |
| NAB `realAWSCloudwatch` | `rds_cpu_utilization_cc0c53` | 5 | 2,384 | 596 | 1,052 | 1 | 1 | 0 | 0 |
| NAB `realAWSCloudwatch` | `rds_cpu_utilization_e47b3b` | 5 | 676 | 170 | 3,186 | 0 | 2 | 0 | 0 |
| NAB `realKnownCause` | `ambient_temperature_system_failure` | 60 | 2,832 | 708 | 3,727 | 0 | 2 | 0 | 0 |
| NAB `realKnownCause` | `cpu_utilization_asg_misconfiguration` | 5 | 10,830 | 3,610 | 3,610 | 0 | 1 | 0 | 0 |
| NAB `realKnownCause` | `ec2_request_latency_system_failure` | 5 | 1,600 | 403 | 2,018 | 2 | 1 | 0 | 0 |
| NAB `realKnownCause` | `machine_temperature_system_failure` | 5 | 1,700 | 426 | 20,557 | 0 | 4 | 0 | 0 |
| NAB `realKnownCause` | `nyc_taxi` | 30 | 4,671 | 1,168 | 4,481 | 0 | 1 | 3 | 1 |
| NAB `realKnownCause` | `rogue_agent_key_hold` | 5 | 535 | 134 | 1,213 | 0 | 1 | 0 | 1 |
| NAB `realKnownCause` | `rogue_agent_key_updown` | 5 | 1,794 | 449 | 3,072 | 0 | 0 | 0 | 2 |
| Microsoft `ecommerce-api-incoming-rps` | `api-01` | 60 | 3,715 | 1,238 | 1,238 | 1 | 2 | 1 | 0 |
| Microsoft `application-crash-rate-1` | `app1-01` | 60 | 209 | 69 | 69 | 3 | 2 | 0 | 0 |
| Microsoft `application-crash-rate-1` | `app1-02` | 60 | 419 | 139 | 139 | 0 | 3 | 0 | 0 |
| Microsoft `application-crash-rate-1` | `app1-03` | 60 | 419 | 139 | 139 | 0 | 1 | 0 | 0 |
| Microsoft `application-crash-rate-1` | `app1-04` | 60 | 419 | 139 | 139 | 3 | 1 | 0 | 0 |
| Microsoft `application-crash-rate-1` | `app1-05` | 60 | 419 | 139 | 139 | 3 | 1 | 0 | 0 |
| Microsoft `application-crash-rate-2` | `app2-01` | 60 | 659 | 221 | 221 | 0 | 2 | 0 | 0 |
| Microsoft `application-crash-rate-2` | `app2-02` | 60 | 662 | 221 | 221 | 0 | 2 | 0 | 0 |
| Microsoft `application-crash-rate-2` | `app2-03` | 60 | 663 | 221 | 221 | 0 | 1 | 0 | 0 |
| Microsoft `application-crash-rate-2` | `app2-04` | 60 | 663 | 221 | 221 | 0 | 1 | 0 | 0 |
| Microsoft `data-ingress-rate` | `ingress-02` | 1 | 9,504 | 3,168 | 3,168 | 0 | 0 | 0 | 1 |
| Microsoft `mongodb-machine-rps` | `machine-01` | 1 | 12,096 | 4,032 | 4,032 | 3 | 3 | 0 | 0 |
| Microsoft `middle-tier-api-dependency-latency` | `outbound-04` | 60 | 432 | 144 | 144 | 0 | 1 | 0 | 0 |
| Microsoft `middle-tier-api-dependency-latency` | `outbound-05` | 60 | 432 | 144 | 144 | 0 | 1 | 0 | 0 |
| Microsoft `middle-tier-api-dependency-latency` | `outbound-08` | 60 | 432 | 144 | 144 | 0 | 1 | 0 | 0 |
| Microsoft `middle-tier-api-dependency-latency` | `outbound-10` | 60 | 432 | 144 | 144 | 0 | 1 | 0 | 0 |
| Microsoft `consumer-purchase-rate` | `purchase-02` | 60 | 749 | 250 | 249 | 0 | 2 | 0 | 2 |

## 정량 결론 기준(≥30)

| 유형 | NAB | Microsoft | 합계 | 데이터셋 내 시간 중첩 병합 | 병합 및 계열 끝 제외 | 기준 충족 여부 |
|---|---:|---:|---:|---:|---:|---|
| Point | 8 | 13 | 21 | 17 | 17 | 미달. 사례 분석 |
| Collective | 27 | 25 | 52 | 30 | 29 | 합산·시간 중첩 병합에서 충족. 계열 끝 제외 시 미달 |
| Contextual | 3 | 1 | 4 | 4 | 4 | 미달. 2개 계열의 사례 분석 |
| Unclear | 9 | 3 | 12 | 11 | 11 | 유형별 정량 대상에서 제외 |
| 합계 | 47 | 42 | 89 | 62 | 61 | — |

독립 장애 ID가 없으므로 원 라벨 사건은 관측에서 구분되는 평가 단위로 센다. 민감도 분석에서 같은 데이터셋·유형의 사건을 시간으로 이어진 그룹으로 묶었다. 예를 들어 여러 API 지연 계열에서 시각이 겹치면 최대 1건으로 취급한다. 해당 묶음은 시간 중첩으로 잡은 보수적 대리값이다. Microsoft의 수집 끝에 닿은 Collective 3건까지 빼면 보수적 합계가 29건이므로, RQ2·RQ4의 운영 데이터 비교는 경계 처리에 따라 결론이 유지되는지 함께 보고한다. 두 데이터셋을 각각 계산한 Collective 건수는 모두 30건 미만이다. [시간 중첩 계산](../eda/real_eval/diagnostics.json)

## 라벨 신뢰성 메모

**NAB 공식 구간과 대표 시점.** test 75,138행에서 공식 평가 구간의 양성은 12,780행(17.009%), 대표 시점의 양성은 49행(0.065%)이다. `label`은 공식 구간의 양 끝 관측을 포함한다. `label_point=1`은 공식 대표 시점만 표시한다. `ec2_cpu_utilization_825cc2`와 `cpu_utilization_asg_misconfiguration`에서는 각각 공식 구간 1개에 대표 시점 2개가 들어 있다. 예를 들어 구간 하나의 개별 이상을 긴 경보로 덮는 것과 대표 시점 하나를 맞히는 것은 점수가 다르다. 데이터 계약의 `event_id`는 공식 구간을 가리킨다. [NAB manifest](../data/eval/real_nab/manifest.json), [NAB EDA](eda_nab.md)

**Microsoft 시점 라벨.** 원 라벨 `1`이 정상 관측 간격으로 연속한 범위를 사건으로 묶었다. test 42건 중 3건은 수집의 마지막 관측에 닿으므로 이후 복귀를 확인할 수 없다. val·test를 가로지른 `app1-02:1`은 Collective이며 test 쪽 18행을 포함한다. 그 전까지의 val 12행과 같은 ID로 보존하고 test 사건 합계에서는 뺐다. `app1-05:8`은 train·val을 가로지른 2행이다. Microsoft 공식 라벨은 이상 여부를 제공하고, 유형은 아래 검수 규칙으로 붙였다. [Microsoft 사건 CSV](../data/eval/real_microsoft/events.csv), [경계 사건 그림](../eda/real_eval/boundary_01.png), [Microsoft EDA](eda_cloud_candidates.md)

**그림 검수.** 합산 test 89건에서 난수 시드 `20261209`로 20건을 한 번씩 뽑았다. 시드는 같은 20건을 재현하는 숫자다. 17건은 유형을 지지했고 3건은 보류했다. `rogue_agent_key_updown/w01`은 대표점 0이 다른 급등과 연결되지 않았고, `machine-01:23`은 유사한 주변 변동과 구별이 어려웠으며, `fe7f93/w01`은 공식 구간 밖에도 유사한 급등이 있었다. 주황은 원 라벨, NAB의 자주색 마름모는 대표 시점, 맥락 사례의 옅은 선은 과거 같은 요일·시각의 관측이다. 같은 분석자가 확인한 결과이므로 독립 판독자 간 일치율은 미확인이다. [판독 CSV](../eda/real_eval/visual_audit.csv), [그림 1–5](../eda/real_eval/audit_01.png), [6–10](../eda/real_eval/audit_02.png), [11–15](../eda/real_eval/audit_03.png), [16–20](../eda/real_eval/audit_04.png)

## 선정 및 분할 규칙

| 자료 | 평가 자격과 표본 선택 | 시간순 분할 |
|---|---|---|
| NAB | W1의 주 분석 24개 중 정상 train이 최소 96행이면서 대표 간격으로 하루치 이상인 23개를 포함했다. `iio_us-east-1_i-a2eb1cd9_NetworkIn`은 정상 train 164행으로 5분 기준 최소 288행에 못 미쳤다. `c6585a`는 양성 0건인 오탐 비교 계열이다. | 공식 구간·대표점 중 가장 이른 양성 행과 원본 80% 지점 중 앞선 시점부터 test를 시작한다. 원본 60% 지점과 test 시작 전 행 수의 80% 중 앞선 시점부터 val을 시작한다. W1의 경계 시각을 고정하고 중복 정리 후 행 수를 다시 셌다. |
| Microsoft | 60개 중 test에 온전한 원 라벨 사건이 없는 31개를 제외했다. 유한 정상 train 96행·하루치 이상, 정상 관측 1일 연속 조건을 모두 만족한 29개를 폴더명 순으로 한 개씩 순회했다. 폴더 안에서는 계열 ID 순을 적용했다. 40개 합산 상한에 따라 17개를 선택하고, 자격을 갖춘 12개는 비용 상한으로 보류했다. | 첫 관측에서 마지막 관측까지의 경과 시간에 대표 간격을 더한 길이의 60%·80%에서 분할한다. 예를 들어 30일치라면 18일을 지난 첫 관측부터 val이다. |

계열 선정에 사용한 test 정보는 Microsoft 원 라벨 사건의 존재 여부다. 유형 판정, 모델 점수, 사건 수에 따른 우선순위는 사용하지 않았다. 최종 관측은 총 189,882행이다. 한 모델의 학습 시간은 이 작업에서 측정하지 않았다. 두 자료에서 동일 시각의 값은 중앙값, Microsoft 라벨은 최댓값으로 합쳤다. NAB의 4개 계열에서 중복 45행이 빠졌고 기계 온도의 시각 역행 1회를 정렬했다. 원천에 빠진 시각은 추가하지 않았다. Microsoft `app1-04` 5행과 `app1-05` 11행의 비유한 값은 같은 분할에서 마지막으로 관측된 유한 값으로 채웠다. 미래 값과 라벨을 이용하지 않고 위치를 manifest에 남겼다. 그중 2행이 test의 라벨 0이고 1행은 train의 라벨 1이다. [NAB manifest](../data/eval/real_nab/manifest.json), [Microsoft manifest](../data/eval/real_microsoft/manifest.json)

NAB의 train·val 양성은 두 라벨 모두 0행이다. Microsoft의 train 664행, val 131행은 원 라벨을 보존했다. train과 val의 입력 창에 양성이 포함되면 학습 및 정상 보정에서 제외한다. 입력 창은 연속 관측 묶음으로, 예를 들어 예측용 24행 입력과 목표 시점에 양성 라벨이 없어야 한다. 실제 로더 확인에서 24행 예측은 40개 모두 정상 val 창을 확보했다. 48행 예측은 `app1-01`과 `app1-05`의 val에서 해당 창이 0개다. [분할별 양성·길이 CSV](../eda/real_eval/summary.csv)

## 유형 판정 규칙과 모델 점수의 독립성

W1의 그림 기반 판정표를 양쪽에 적용했다. NAB에서는 공식 구간 안의 W1 판독 범위를, Microsoft에서는 원 라벨 중 가시적인 변화의 핵심 관측을 표시했다. 핵심 범위는 유형을 해석하는 근거이며 `events.csv`의 원 라벨 경계를 바꾸지 않는다. `start`는 0부터 세는 CSV 행 번호이고 `stop`은 끝 다음 행이다. 예를 들어 `[10, 12)`는 10·11행이다. [NAB W1 근거](../eda/nab/windows.csv), [Microsoft 유형 판독](../eda/real_eval/microsoft_type_review.csv)

| 유형 | 동일하게 적용한 판독 기준 |
|---|---|
| Point | 1–2행에서 큰 이탈 후 앞뒤 수준 또는 진동대로 복귀한다. 주변 중앙값 대비 강건한 표준화 이탈 `z`가 4보다 크면 강한 근거로 삼는다. 3–4이면 전역 정상값의 1–99백분위 범위도 벗어나야 한다. 예를 들어 주변 척도 2에서 값이 중앙값보다 8 크면 절대 `z`는 4다. |
| Collective | 3행 이상에서 수준 이동, 하강·반등, 변동 증가 또는 급등 밀집이 이어져 한 파형이나 상태 변화가 보인다. 수집 끝에 닿으면 복귀 여부를 따로 표시한다. |
| Contextual | W1의 두 조건인 전역 정상값 범위와 반복 시간대 이탈을 함께 요구한다. 핵심 관측의 80% 이상이 전역 정상값 1–99백분위 안이고, 절반 이상이 대응하는 정상 train 관측의 90% 이상보다 높거나 낮아야 한다. 각 시각의 과거 비교값은 최소 4개다. 예를 들어 전역 범위 안의 API 수요 2행이 같은 요일·시각의 과거 22개보다 모두 낮다. |
| Unclear | 비슷한 파형이 주변에서 반복되거나, 원 라벨과 관측이 어긋나거나, 시간대 근거가 부족해 유형을 분리하기 어렵다. Microsoft에서 train·val에만 닿는 사건도 유형 검수 범위 밖이라 `Unclear`로 둔다. |

W1의 초기 맥락 보조 통계는 시간대 중앙값에서 벗어난 정도였다. 최종본은 **비교 관측의 순위**로 두 자료를 동일하게 확인했다. 현재 계절 기준 모델 `calendar_median`은 같은 시간대 중앙값을 예측값으로 삼고 예측 오차의 제곱을 점수로 낸다. 이번 판정은 원 라벨이 있는 구간에서 과거 비교값보다 큰지·작은지 세고 그림을 판독한다. 두 방식 모두 반복 시간대를 사용하므로 실제 맥락 4건의 비교는 사례 수준으로 해석한다. 예측 모델의 직전 관측·이동평균·신경망 오차와 복원 모델의 재구성 오차를 유형 판정에 사용하지 않았다. 구간 통계 모델 `segment_statistics`는 train의 고정 길이 창에서 평균·표준편차·평탄도를 계산한다. 이번 Collective 판독은 원 라벨 주변에서 사람이 지속·복귀·묶음 형태를 확인했다. [탐지 모델 코드](../src/models.py), [맥락 사례의 순위 근거](../data/eval/real_microsoft/events.csv)

Microsoft의 W2 자동 판정은 비교 자료로 보존했다. 온전한 test 사건 42건 중 24건이 최종 유형과 일치했다. W2 Collective 4건은 W1 판독에서 Point였다. 예를 들어 `app1-04:22`의 양성 4행 중 한 값만 894로 크게 올랐다. 원 라벨을 그대로 유지하므로 사건 형상의 유형과 양성 행 수는 다를 수 있다. [W2 원 사건표](../eda/microsoft_cloud/events.csv), [최종 Microsoft 사건표](../data/eval/real_microsoft/events.csv)

## Microsoft 1분 → 5분 리샘플 비교

리샘플은 여러 관측을 더 긴 간격으로 합치는 전처리다. 같은 분할 내 각 5분 칸의 값은 평균, 원 라벨은 최댓값을 사용했다. 예를 들어 한 칸 안에 1분 양성이 하나라도 있으면 그 칸은 양성이다. 선택된 1분 계열 2개의 test 사건 7건을 원본과 나란히 확인했다. 5건의 유형이 바뀌었다. `machine-01:24`의 지속 고수준 4행은 한 칸으로 압축되어 Collective에서 Point가 됐다. `machine-01:21`의 피크는 1,502에서 985.8로 낮아져 Point 근거가 약해졌다. 같은 계열의 연속 양성 묶음도 6개에서 5개로 줄었다. 최종본은 원래 간격을 유지한다. [비교표](../eda/real_eval/resampling.csv), [사건 수 집계](../eda/real_eval/diagnostics.json), [비교 그림 1–5](../eda/real_eval/resample_01.png), [6–7](../eda/real_eval/resample_02.png)

## 3.6 EDA 결과 및 모델링 시사점

| 데이터에서 발견한 문제 | 근거 수치 | 모델링 시사점 | 관련 RQ |
|---|---|---|---|
| 정상으로 표시된 구간에서도 짧은 급등이 반복된다. | NAB `24ae8d`의 정상 train 99백분위는 0.202다. test의 두 공식 라벨이 모두 0인 구간에 이 값을 넘는 한 행짜리 급등이 2회 있다. | 짧은 극값 경보가 낸 오탐률과 예측·맥락이 그 경보를 줄이는지를 함께 확인한다. | RQ1, RQ3, RQ4 |
| 수준 이동이 공식 평가 구간 이후에도 지속한다. | NAB `ac20cd/w01`의 근거 앞·중간·뒤 중앙값은 33.10 → 99.25 → 99.19다. 상승 근거는 202행에 걸친다. | 수준 전환 검출과 전환 이후의 오탐률을 함께 비교한다. 시점 오차와 평균 창의 집계 방식을 예측·복원에 동일하게 적용한다. | RQ2, RQ4 |
| 사건 유형과 공식 양성 범위가 다른 정보를 담는다. | NAB test 75,138행 중 공식 양성은 12,780행(17.009%), 대표점 양성은 49행(0.065%)이다. `24ae8d/w01`은 201행을 양성으로 채점하지만 근거 급등은 1행이다. | 동일한 탐지 점수로 공식 구간 사건 재현율과 대표 시점 기준 정밀도·재현율을 각각 보고한다. | RQ1, RQ2, RQ4 |
| 짧은 사건의 유형이 관측 간격에 민감하다. | 1분 자료를 5분으로 합치면 검토 대상 7건 중 5건이 바뀐다. `machine-01:24`는 5개 원 라벨 시점이 한 칸으로 합쳐진다. | 원래 간격 결과를 유지하고 모델의 입력 창과 점수 집계 범위를 행 수와 실제 시간으로 함께 표시한다. | RQ1, RQ2, RQ4 |
| 운영 자료의 맥락 이상이 적고 집중되어 있다. | Contextual 4건 중 3건이 NAB 택시, 1건이 Microsoft API 수요다. 기준은 30건이다. | 다양한 계열 주기와 다른 원인의 유형별 비교는 맥락 주입 평가에서 수행한다. 운영 데이터에서는 파형과 각 방식의 점수를 함께 제시한다. | RQ3, RQ4 |
| 라벨을 제외하면 일부 검증 창이 부족하다. | Microsoft val 양성 131행을 유지한다. 48행 입력의 정상 val 창은 `app1-01`과 `app1-05`에서 0개이고, 24행 입력은 두 자료 전부에서 최소 5개다. | 정상 검증 창 수를 길이별로 기록하고, 40개 공통 비교의 기준 창은 24행 이하로 맞춘다. | RQ1, RQ2, RQ3, RQ4 |
| 여러 계열에 동시에 나타난 사건이 건수를 늘릴 수 있다. | 운영 Collective는 52건이다. 데이터셋 내 시간 중첩을 묶으면 30건이고 계열 끝까지 제외하면 29건이다. | 모델 차이를 산출할 때 계열 및 겹친 사건의 집중도를 함께 보고한다. 운영 정량 결론이 어느 경계 처리에서 성립하는지 표시한다. | RQ2, RQ4 |

## 재현과 검사

```sh
.venv/bin/python -I scripts/build_real_eval.py
.venv/bin/python -I scripts/check_contract.py data/eval/real_nab data/eval/real_microsoft
```

두 데이터셋과 검수 폴더의 파일 59개는 빌드 재실행 전후 SHA-256 해시가 각각 같았다. SHA-256은 파일 내용을 비교하는 지문이다. 경로별 해시를 경로순으로 이어 계산한 지문은 `b63ff40d0c9989bd1322f2440ff543c58f73fc9767afab0cd03629c9e70745bf`다. 계약 검사는 열, 값, 시각과 분할 경계, 학습·검증 양성 개수, 사건 경계와 행별 양성의 일치를 확인한다. 두 운영 데이터셋과 `synth_dev`, `synth_eval`, `synth_mixed`를 같은 검사기로 확인했다. 원천과 행별 양성을 다시 대조했고, 끝 경계를 한 행 줄인 사건을 검사기가 거부하는 것도 확인했다. [빌드 스크립트](../scripts/build_real_eval.py), [공통 검사기](../scripts/check_contract.py)
