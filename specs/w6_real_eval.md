Task: 실제 운영 데이터 평가셋 확정 (NAB + Microsoft Cloud Monitoring)

FRAMEWORK.md에 "확정 사항"과 "데이터 계약"이 추가됐다. 먼저 읽어라. W1이 만든 reports/eda_nab.md (eda/nab/windows.csv, manual_review.csv 포함) 와 W2가 만든 reports/eda_cloud_candidates.md, eda/microsoft_cloud/events.csv 를 근거로 한다.

목표: 실제 데이터 평가셋을 데이터 계약 형식으로 고정하고, 보고서 3.6절 "EDA 결과 및 모델링 시사점" 초안을 만든다.

1. 파일 선정 (계산 예산 고려):
   - NAB: 주 분석 24개 파일 중 평가 가능한 파일(추천 분할에서 train이 충분한 것). train이 너무 짧은 파일(예: iio NetworkIn 164행)은 제외 사유 기록.
   - Microsoft: 60개 중 test에 원 라벨 사건이 있고 train 정상이 충분한 계열. 1분 간격의 긴 계열은 5분 평균 리샘플 허용(라벨은 구간 내 max). 리샘플이 유형 판정을 바꾸는지 확인해 기록.
   - 전체 계열 수가 많으면 대표 표본으로 줄이되(목표: 두 데이터 합 30~40개 계열), 선정 규칙을 먼저 쓰고 따른다. test 결과를 보고 고르지 않는다.
2. 분할: NAB는 eda_nab.md의 추천 분할, Microsoft는 시간순 60/20/20. train/val의 라벨 사건은 계약대로 기록.
3. 유형 라벨: test 사건마다 사전 고정 규칙으로 anomaly_type을 부여(W1 규칙과 W2 보강 규칙 중 하나로 통일하고 그 규칙을 문서화). 규칙이 평가 대상 모델(예측/복원/맥락 탐지기)과 같은 계산을 쓰지 않도록 점검해 기록. 무작위 20건 그림 검수.
4. NAB는 라벨을 두 가지로 제공: 공식 window 라벨(label)과 대표 시점 라벨(추가 열 `label_point`). 계약에 열을 하나 추가하는 것이므로 manifest에 명시.
5. 출력: data/eval/real_nab/, data/eval/real_microsoft/ (데이터 계약 형식), 계약 검사 스크립트 scripts/check_contract.py (다른 데이터셋에도 쓸 수 있게) PASS.
6. 보고서 reports/eda_real_eval.md:
   - 결론 3줄 → 선정 파일 표(원천, 간격, train/val/test 길이, test 사건 수 유형별) → 유형별 test 사건 합계와 "정량 결론 기준(≥30) 충족 여부" 표 → 라벨 신뢰성 메모.
   - 3.6절 초안: "데이터에서 발견한 문제 | 근거 수치 | 모델링 시사점 | 관련 RQ" 표. 예: 정상 스파이크 반복(24ae8d) → 국소 이상치만으로는 오탐 → 예측·맥락 필요 / 수준 이동 지속 → 고정 임계값 오탐, 집계 방식 통제 / 맥락 사례 희소 → 주입 필요 등. 모든 행에 수치 근거.

편집 범위: data/eval/real_*, scripts/build_real_eval.py, scripts/check_contract.py, eda/real_eval/, reports/eda_real_eval.md. 다른 워커가 src/, scripts/inject*.py, data/eval/synth_* 를 작성 중이다. 건드리지 마라.
완료 증거: 빌드 스크립트 재실행 해시 일치, check_contract PASS. worker_done에 유형별 test 사건 수 요약.
Placement: this machine (local), the user named it.
