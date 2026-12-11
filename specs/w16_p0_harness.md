Task W16: PLAN_v3의 P0 측정 장치 만들기 (원천 확대, 개발/평가 원천 분리, 평가셋 재생성, 고정 측정 스크립트)

먼저 읽어라 (상대 경로 기준 /Users/cracker/Developer/DNN/secant): reports/PLAN_v3.md (전체, 특히 1·2·3절), FRAMEWORK.md, reports/eda_injection_v2.md, reports/INJECTION_rationale.md, reports/results_e1_point.md, scripts/inject_v2.py, scripts/inject_point.py, scripts/inject_sources.py, scripts/evaluate.py, src/run.py, configs/e1_e3.yaml, eda/microsoft_cloud/series.csv, eda/nab/files.csv.

목표: 이후 모든 개선 시도(P2)가 한 명령으로 같은 방식으로 측정되도록, 검정력이 충분하고 평가 원천이 분리된 데이터와 측정 스크립트를 만든다. 결과를 좋게 만드는 작업이 아니다.

## A. 원천 선정 (규칙을 먼저 코드로 고정한 뒤 적용)
- 강한 일주기 후보: eda/microsoft_cloud/series.csv 에서 train_clean_max_days ≥ 10, acf_daily ≥ 0.45, stl_daily_strength ≥ 0.5 (현재 13개, purchase-03·api-01·outbound-13 포함). 기존 원천 nyc_taxi 포함.
- 약한 주기·정상 스파이크 후보(CPU 성격): 기존 aws_24ae8d, aws_c6585a 외에 NAB realAWSCloudwatch CPU 계열 중 공식 이상 창(앞뒤 6시간 여유)을 뺀 연속 정상 블록에서 학습 60%가 7일 이상인 것.
- 분할 규칙: 기존 원천 6개(nyc_taxi, api-01, purchase-03, outbound-13, aws_24ae8d, aws_c6585a)는 이미 많이 봤으므로 전부 개발 풀(dev)로 간다. 새 원천은 고정 seed로 무작위 분할한다. 평가 풀(eval)에는 강한 일주기 원천 7개 이상, 약한 주기 원천 2개 이상이 들어가게 층화한다. 나머지는 dev로 간다. 분할 결과와 seed를 data/eval/source_split.json에 저장한다.
- 선정 규칙과 결과 표(원천, 간격, 학습 일수, 일 ACF, STL 일주기, 정상 스파이크 /천, 풀)를 보고서에 넣는다.

## B. 평가셋 재생성
- synth_dev2: dev 풀 원천만 쓴다. synth_eval2: eval 풀 원천만 쓰고, 새 seed를 쓴다. 기존 synth_dev/synth_eval/synth_point는 건드리지 않는다.
- 유형: Point(1·2·3·5σ 전역 스파이크 + 크기 2·3·4·6 국소 스파이크, results_e1_point.md 정의), 수준 이동, 진폭 축소, 분산 증가, 일주기 제거(2시간 경계 연결 수정판), Contextual 세부 유형(기존 정의). 주입 파라미터·유형 검증 관문은 기존 inject_v2 동결 설정을 그대로 쓴다. 관문 결과가 원천마다 달라도 규칙을 바꾸지 않는다.
- 목표: synth_eval2에서 관문 통과 사건이 세부 유형별 30건 이상(Contextual 합계 60건 이상, Contextual 원천 5개 이상). 미달하면 원천당 사건 수를 늘려서 맞추되, 사건 간격과 비겹침 규칙은 지킨다. 그래도 미달이면 미달 사실과 이유를 보고한다.
- synth_eval2는 생성 후 manifest·사건 수·해시만 확인한다. 모델 점수를 내지 않는다. 생성 코드와 설정의 해시를 data/eval/synth_eval2/LOCK.json에 남긴다.

## C. 고정 측정 스크립트
- scripts/hc_measure.py: `python -I scripts/hc_measure.py --rq {1,2,3,4} --model <name> [--dataset synth_dev2] [--seeds 0,1,2]` 한 명령으로 JSON을 낸다. --dataset synth_eval2 는 환경변수 SECANT_OPEN_EVAL=1 이 없으면 거부한다.
- 출력 JSON: 대상 유형 PR-AUC(원천 평균, 원천 단위 부트스트랩 1,000회 95% CI), 같은 구조 학습 안 한 버전 PR-AUC, 학습 없는 기준선 중 최고 PR-AUC와 그 이름, 학습 이득(PLAN_v3 2절 정의)과 그 CI(짝 부트스트랩), 보호 지표(정상 오탐률, 1주 메아리 오탐률), seed별 값, 처리한 계열 수와 사건 수, 오류 수.
- RQ별 대상 유형: RQ1 = 국소 스파이크 전체 + 1·2σ 전역(천장 회피), RQ2 = 수준 이동·진폭 축소·분산 증가, RQ3 = Contextual 전체, RQ4 = 전 유형 중 최저 유형 PR-AUC.
- 평가 규칙은 기존과 같다: 2시간 공통 집계(최소 4시점), val 정상 점수 99백분위 임계값, 시점 집계를 주 지표로. 기존 run.py/evaluate.py를 재사용하고 새 평가 로직을 따로 만들지 않는다.
- results/hillclimb/decision.tsv 를 만든다. 열: id, rq, hypothesis, change, before, after, delta, tests, verdict, note.

## D. 측정 장치 민감도 확인 (benchmark-checklist)
synth_dev2에서 다음 세 대비가 재현되는지 확인하고 보고한다. 재현되지 않으면 원인을 찾아 보고하고, 측정 장치를 고치기 전에는 고정하지 않는다.
1. Contextual: 달력 기준선 PR-AUC > LSTM PR-AUC.
2. 국소 스파이크 크기 2~3: LSTM > 학습 안 한 LSTM.
3. 전역 5σ: 모든 모델 사건 재현율 ≈ 100%.
같은 명령을 두 번 돌려 결과 해시가 같은지(결정성)도 확인한다.

## E. 기준선 기록
기존 모델 전부(persistence, moving_average, segment_statistics, calendar_median, mlp, rnn, lstm, mlp_ae, lstm_ae, context_lstm 3종, 각 학습 안 한 버전)를 synth_dev2에서 측정해 RQ별 기준선 줄을 decision.tsv에 verdict=baseline으로 기록한다. 창 길이는 기존 E0에서 고른 값을 그대로 쓴다.

## 산출물
scripts/select_sources_v3.py, scripts/hc_measure.py, data/eval/source_split.json, data/eval/synth_dev2/, data/eval/synth_eval2/ (+LOCK.json), results/hillclimb/decision.tsv, results/hillclimb/baseline/*.json, reports/w16_harness.md.
보고서: 결론 3줄 → 원천 선정 표 → 사건 수 표(dev2, eval2 각각 세부 유형별) → 민감도 확인 3개 결과 → RQ별 기준선 표(학습 이득 포함) → 남은 문제. 완결 문장, 처음 나오는 용어 풀이와 예시, 한국어.

편집 범위: 위 산출물 경로, scripts/ 새 파일, src/ 는 추가만(기존 동작 불변, 테스트 추가), tests/. 기존 data/eval/의 다른 폴더와 results/의 기존 파일은 수정하지 않는다.
완료 증거: pytest 통과, 결정성 확인 로그, 민감도 3개 결과, 사건 수 표. worker_done에 원천 수(dev/eval), eval2 세부 유형별 사건 수, 민감도 결과, RQ별 기준선 학습 이득을 적는다.
판단이 필요하면 ask.
Placement: this machine (local), the user named it.
