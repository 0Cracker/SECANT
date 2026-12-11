# 최종 보고서 틀 (한국어 초안)

작성 2026-12-11. 이 틀을 확인받은 뒤 본문을 채우고, 한국어판을 확정한 다음 영어판을 만든다.

## 0. 쓰는 원칙

- **이야기 축 하나.** "서버 지표 이상 탐지에서 딥러닝은 언제 통계 기법보다 나은가"라는 질문 하나로 모든 절을 엮는다. RQ1~RQ4는 이 질문을 유형별로 쪼갠 하위 질문으로 둔다.
- **평가 기준과 절의 대응.** 수업 평가 기준 일곱 개 중 보고서가 맡는 다섯 개를 절에 하나씩 대응시킨다(아래 표).
- **실패를 숨기지 않는다.** "안 된 것과 원인"은 해석 품질 점수의 재료다. 각 결과 절에 "예상과 달랐던 점, 원인 확인"을 한 단락씩 둔다.
- **숫자는 파일에서.** 모든 수치 옆에 근거 파일을 각주로 단다. 사전등록 검정(확증)과 탐색 분석을 표와 문장에서 구분한다.
- **분량 목표.** 본문 10~14쪽, 부록 별도. 그림 6~8개, 표 5~7개.

| 평가 기준 | 주로 답하는 절 |
|---|---|
| 문제 정의와 동기 | 1 서론, 2 문제 정의 |
| 수업 개념의 올바른 구현과 적용 | 4 방법 |
| 실험 설계와 기준선 비교 | 5 실험 설계 |
| 평가의 질과 해석 | 6 결과, 7 논의 |
| 코드 정리와 재현성 | 부록 A, README |

## 제목 (안)

**When Does Deep Learning Help Server Anomaly Detection? A Type-wise Comparison of LSTM-based Detectors against Structure-aware Statistical Baselines**

한국어 작업 제목: 서버 지표 이상 탐지에서 딥러닝은 언제 통계 기법보다 나은가: 이상 유형별 비교

## 초록 (5~6문장, 마지막에 씀)

1. 문제: 서버 지표 경보는 고정 임계값으로는 주기 지표에서 오탐과 미탐을 동시에 낸다.
2. 접근: 이상을 Point, Collective, Contextual로 나누고, 예측 LSTM, LSTM 오토인코더, 맥락 LSTM, 결합(Hybrid)을 학습 없는 통계 기준선과 같은 측정 장치에서 비교했다.
3. 설계: 개발/평가 원천 분리, 학습 안 한 대조군, 사전등록 12개 검정과 Holm 보정.
4. 결과: 학습 효과는 있었지만(학습 vs 미학습), 구조를 아는 통계 기법(STL 잔차, 달력 중앙값)을 넘지 못했다. 진폭 축소는 단순 분산 비율이 가장 잘 잡았다.
5. 원인: 단변량, 강한 일주기, 통계량으로 정의한 주입이라는 조건. (W27 결과로 한 문장 보강)
6. 의미: 딥러닝이 유리할 조건(다변량, 동료 비교, 장애 주입 데이터)을 제시.

## 1. 서론 (1쪽)

- 운영 맥락: 경보 피로, 고정 임계값의 한계(낮 피크 vs 새벽 이상). 그림 1: 같은 지표에서 고정 임계값이 실패하는 예.
- 프로젝트 목표: 서버 이상 탐지 모델 개발. 이를 위해 이상 정의를 유형으로 쪼갰다.
- 핵심 질문 한 문장과 기여 3개(불릿):
  - 같은 측정 장치에서 6개 방식 × 3개 유형 비교와, 학습 효과를 분리하는 미학습 대조
  - 딥러닝이 통계를 넘지 못한 원인을 사례와 주입 전후 비교로 확인(진폭 축소, 메아리 오탐)
  - 주입 기반 평가의 설계 편향을 진단하고 개선 방향 제시
- 입력과 출력 정의(영상 1부와 같은 문장): 입력은 지표 하나의 최근 창과 달력 정보, 출력은 시점별 이상 점수와 경보.

## 2. 문제 정의 (1쪽)

- 3유형 정의와 서버 예시(표 1). Point = GC나 재시도 스파이크, Collective = 배포 후 수준 이동, 프로세스 정지로 평평해짐, 분산 증가, Contextual = 새벽에 낮 수준 트래픽.
- RQ1~RQ4를 표 하나로(질문, 대상 유형, 탐지 원리, 비교 대상).
- 가설은 각 RQ 한 줄. "딥러닝이 이긴다"가 아니라 "학습이 기준선 대비 이득을 주는가"로 쓴다.
- 범위 제외: 다변량, 글로벌 모델, 임계값 최적화, 경보 운영(근거 한 줄씩).

## 3. 데이터 (1.5쪽)

- 출처: Microsoft Cloud Monitoring, NAB(AWS CloudWatch, NYC taxi). 원천 선정 기준(정상 학습 길이, 일주기 강도)과 그 기준이 이후 결과에 준 영향을 여기서 예고만 하고 7절에서 다룬다.
- **원천 단위 분리**: 개발 11개, 평가 9개(평가 원천은 최종 평가 전까지 열지 않음). 그림 2: 원천 → 시간순 60/15/25 분할 → test에만 주입.
- 인공 주입: 세부 유형 15개, 강도, 길이, 사건 간격 규칙(표 2). 평가셋 239개 계열, 1,157개 사건.
- 주입 검증과 그 한계: 관문 규칙, 주 지표는 관문 통과와 무관하게 전체 사건으로 계산.
- 실제 데이터: NAB 22개, Microsoft 17개 원천의 원 라벨. 유형 라벨이 없어 유형 비교에는 쓰지 못하고 강건성 확인에 쓴다.
- 전처리: train 정상 통계로 표준화, train 분산 0 계열 제외(1개), 이상 라벨 포함 창은 학습에서 제외.

## 4. 방법 (2쪽)

- 그림 3: 점수 계산 흐름(창 → 모델 → 오차 → 점수 → val 99백분위 경보선).
- 학습 모델(수업 개념과 연결해 한 단락씩):
  - 예측 LSTM (Lecture 10, RNN/LSTM): 다음 값 예측 오차
  - LSTM 오토인코더 (Lecture 4, Autoencoder): 창 복원 오차
  - 맥락 LSTM: 달력 특징(시각, 요일)을 입력에 추가
  - Hybrid: 4개 탐지기 점수를 검증 정상 대비 꼬리 확률로 바꿔 Fisher 결합
  - 학습 안 한 대조군: 같은 구조, 초기 가중치. "학습이 무엇을 더했는가"를 분리하는 장치
- 통계 기준선: 이동평균, 지속성, 달력 중앙값, 구간 통계, 달력 잔차 구간 통계, Rolling Z-score, STL 잔차, Rolling Statistics. 각 한 줄 수식.
- 표 3 학습 설정: Adam, 학습률 1e-3, 은닉 32, 2층, dropout 0.1, 최대 40 epoch, 조기 종료 patience 5, 배치 = 학습 창 수 ÷ 20(epoch당 갱신 약 20회), 손실 MSE, 학습 창 상한 5,000, 시드 3개. 입력 창: LSTM 24h, LSTM-AE 12h, 통계 기법은 개발셋에서 선택.
- 설계 결정과 이유(짧은 표): 점수 집계 창을 모델 입력 길이와 분리한 이유, 배치 크기 규칙의 이유 등. "이전 실험에서 이것 때문에 결론이 뒤집힐 뻔했다"를 근거로 쓴다.

## 5. 실험 설계 (1.5쪽)

- 지표: 시점 PR-AUC(주), 사건 재현율, 정상 오탐률, VUS-PR(보조). 각각 한 줄 정의와 숫자 예.
- 집계: 원천 → 시드 → 세부 유형 순서의 평균, 원천 부트스트랩 95% 신뢰구간, 원천 교환 순열 검정.
- 개발 루프(hillclimb): 개발셋에서만, 변경 하나씩, 유지/되돌리기 규칙. 결정 기록(.audit/v3-hillclimb.tsv, 정정 행 포함 31행). 표 4: RQ별 시도 수와 최종 후보.
- 사전등록: 평가 전에 비교 12개 고정(SHA 지문), Holm 보정. 사전등록 과정의 결함(개발 결과를 본 뒤 9건 → 12건, 7원천 검정은 Holm으로 유의 도달 불가)을 여기서 공개.
- 탐색 분석의 위치: 6×3 통계 비교와 W27 원천 분해는 평가 후 추가한 분석임을 명시.

## 6. 결과 (3쪽)

### 6.1 핵심 표: 6개 방식 × 3개 유형
- 표 5: 6×3 PR-AUC(+통계 Hybrid 행), 그림 4: 같은 내용의 히트맵. 사건 재현율과 오탐률은 표 5b.
- 한 단락 요약: STL 잔차가 LSTM과 동급 이상, 수준 이동만 Hybrid 우위, 진폭 축소는 Rolling Statistics.

### 6.2 사전등록 검정 (RQ별)
- 표 6: 12개 검정(차이, 95% CI, Holm p, 판정).
- RQ1: 학습 효과 있음(S1), 이동평균 대비 차이 없음(S2).
- RQ2: 복원 = 예측(S3), 달력 잔차 통계 대비 차이 없음(S5).
- RQ3: 학습 효과는 CI상 있으나 Holm 미달(S6), 달력 중앙값 대비 차이 없음(S7).
- RQ4: 합성·NAB 차이 없음, Microsoft에서만 Hybrid 우위(M1).

### 6.3 무엇이 안 됐고 왜 (원인 확인)
- 진폭 축소: 복원 모델은 평평한 창을 쉽게 되살려 점수가 내려간다(주입 전후 같은 시점 비교 75~86%). Rolling Statistics는 반대로 작동. 그림 5: amplitude_reduction 사례.
- 메아리 오탐: 과거 같은 시각 값 입력이 1주 뒤 오탐을 만든다(E3 기준 10.2% → 시각·요일만 쓰면 0.8%).
- 개발 → 평가 반전: RQ1 앙상블 +0.067 → −0.040. 다중 시도로 부푼 개발 결과의 예.
- 원천 성질과 학습 이득(W27): 그림 6. 판정 A/B/C/D에 따라 한 단락.

### 6.4 실제 데이터와 시연
- NAB, Microsoft PR-AUC 요약과 평가 범위 정의에 따른 순위 변화.
- 그림 7: 실제 계열 하나에서 모델별 점수와 경보(영상 시연과 같은 그림).

## 7. 논의 (1.5쪽)

- **왜 통계가 대등했나**: 이상 정의와 탐지기의 일치(표: 주입 규칙 ↔ 그것을 직접 계산하는 탐지기), 강한 일주기 원천 선정, 짧은 계열과 로컬 학습. W27 결과로 어느 원인이 지지되는지 서술.
- **현업과의 연결**: 운영 시스템이 통계 기준선 중심인 이유, 오탐 비용. 딥러닝이 의미를 갖는 영역(다변량 관계, 동료 비교, 대규모 지표).
- **주입 평가에 대한 교훈**: 탐지기와 독립적인 주입 검증, 난이도 등급 보고, 사소함 검사(Wu & Keogh).

## 8. 한계 (0.5쪽, 불릿)

- 원천 7~9개, Contextual 원천 7개, day_profile_swap 15건
- 주입 방식의 통계 편향과 관문 설계
- 사전등록 변경 이력과 Holm 도달 불가 검정
- 단변량, 로컬 모델, 고정 모델 크기
- 실제 데이터의 유형 라벨 부재, NAB 라벨 구간 문제
- 6×3 비교와 W27은 탐색 분석, 다중비교 미보정

## 9. 결론과 개선 방향 (0.5쪽)

- 발견 3개를 한 문장씩.
- 개선 방향 3개: 장애 주입(카오스 실험)으로 만든 데이터, 실제 라벨이 있는 다변량 서버 데이터(SMD), 운영 장애 모양 기준의 유형 재정의와 다변량·동료 비교 모델.

## 참고문헌 (서지 정보는 최종본 전에 확인)

- Chandola, Banerjee, Kumar (2009). Anomaly detection: A survey. ACM Computing Surveys.
- Hochreiter, Schmidhuber (1997). Long short-term memory. Neural Computation.
- Malhotra et al. (2015). Long short term memory networks for anomaly detection in time series. ESANN.
- Malhotra et al. (2016). LSTM-based encoder-decoder for multi-sensor anomaly detection. ICML Workshop.
- Cleveland et al. (1990). STL: A seasonal-trend decomposition procedure based on loess. Journal of Official Statistics.
- Lavin, Ahmad (2015). Evaluating real-time anomaly detection algorithms: the Numenta Anomaly Benchmark. ICMLA.
- Paparrizos et al. (2022). Volume under the surface: a new accuracy evaluation measure for time-series anomaly detection. PVLDB.
- Wu, Keogh (2021). Current time series anomaly detection benchmarks are flawed and are creating the illusion of progress. IEEE TKDE.
- Liu, Paparrizos (2024). The elephant in the room: towards a reliable time-series anomaly detection benchmark (TSB-AD). NeurIPS Datasets and Benchmarks.
- Ren et al. (2019). Time-series anomaly detection service at Microsoft. KDD.
- Hochenbaum, Vallis, Kejariwal (2017). Automatic anomaly detection in the cloud via statistical learning. arXiv.
- Holm (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics.
- Microsoft Cloud Monitoring Dataset: 출처 표기 형식은 reports/DECISION_dataset.md에서 확인.

## 부록

- A. 재현: 환경, 한 명령 재현, 결과 파일 지도(README와 같은 내용 요약)
- B. 세부 유형 15개 표 전체(W26)
- C. 개발 루프 결정 기록 요약(31행 중 핵심)
- D. 학습 이득 전체 표(P3)
- E. 바로잡은 설계 문제 목록(RESULTS.md 2절)

## 그림과 표 목록 (만들 것 표시)

| 번호 | 내용 | 상태 |
|---|---|---|
| 그림 1 | 고정 임계값 실패 예 | 새로 |
| 그림 2 | 데이터 분할과 주입 흐름 | 새로 |
| 그림 3 | 점수 계산 흐름 | 새로 |
| 그림 4 | 6×3 히트맵 | 새로 (pr_auc.json) |
| 그림 5 | 진폭 축소 사례 | 있음 (W26) |
| 그림 6 | 일주기 강도 vs 학습 이득 | W27 진행 중 |
| 그림 7 | 실제 계열 시연 | 새로 |
| 표 1~6 | 유형 정의, 주입, 설정, 개발 루프, 6×3, 사전등록 | 수치 있음, 정리만 |
