Task: SECANT 후보 데이터셋 조사·EDA — 클라우드/서비스 운영 지표 데이터셋 (Microsoft Cloud Monitoring 외)

먼저 /Users/cracker/Developer/DNN/secant/FRAMEWORK.md 를 읽어라. 연구 목적, RQ1~4, 선정 체크리스트, 공용 환경 규칙이 있다.

목표: NAB 외에 "실제 클라우드/서비스 운영 지표"로 RQ1~4를 검증할 수 있는 단변량 라벨 데이터셋을 찾아 비교하고, 가장 유망한 것 1~2개는 직접 받아 EDA 한다.

조사 대상 (실제 존재·접근 가능 여부를 먼저 확인. 없는 것은 없다고 써라):
- Microsoft Cloud Monitoring 데이터셋 (Microsoft Anomaly Detector / SR-CNN 논문(KDD'19) 관련 공개분, microsoft/anomalydetector 저장소, TSB-UAD/TSB-AD 등 벤치마크 내 수록 여부)
- AIOps Challenge 2018 KPI (IOPS)
- WSD (Web Service Dataset, Zhang et al.)
- Yahoo S5 Webscope (라이선스·접근 조건)
- 그 밖에 찾은 운영 지표 데이터셋 (예: SMD는 다변량이므로 채널 단위 사용 가능성만 언급)

각 후보에 대해 표로: 출처 URL, 라이선스/접근 조건, 시계열 수, 길이·간격, 라벨 방식(시점/구간), 이상 비율, 운영 지표 여부, 유형(Point/Collective/Contextual) 사례가 있을 가능성.

받을 수 있고 유망한 1~2개는 data/<name>/ 에 받고 scripts/eda_<name>.py 로:
- 시계열 수, 길이, 간격, 결측, 이상 사건 수·지속시간 분포, 이상 비율
- 주기성(ACF 일/주 주기, STL 계절성 강도), 추세, 변동성
- 이상 사건 유형 분류: 규칙을 먼저 정의(Point: 1~2시점, 정상분포 대비 극단값 / Collective: 연속 구간의 형태·수준 이상 / Contextual: 값은 전체 정상 범위 안인데 같은 시간대·주기 기준으로 이탈) 후 자동 분류 + 무작위 표본 20개 그림으로 육안 검수. 전체 사례 수 표(유형별).
- 정상 학습 구간 확보 가능성(시간순 split 시 train에 이상이 얼마나 섞이는지)
- 데이터가 매우 크면 대표 표본(예: 30개 시계열)을 뽑고 추출 방식을 기록.

산출물 (이 경로만 편집): data/<name>/, scripts/eda_<name>.py, eda/<name>/, reports/eda_cloud_candidates.md
보고서 구성: 결론 3줄 → 후보 비교표 → 받은 데이터 EDA → 유형별 사례 수 → 체크리스트 7항목 점수(충족/부분/미충족 + 근거) → 추천.

완료 증거: 스크립트 재실행으로 표가 재생성됨(명령을 보고서 끝에 기록). worker_done에 결론 3줄과 추천 데이터셋을 요약.
다른 워커가 data/nab, data/tab 등 다른 폴더와 다른 보고서를 작성 중이다. 그 파일들은 건드리지 마라. .venv 를 재생성하지 마라. 계정 로그인이 필요한 데이터는 받지 말고 접근 조건만 기록해라.
Placement: this machine (local), the user named it.
