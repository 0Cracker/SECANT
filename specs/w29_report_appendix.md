# W29: 최종 보고서 부록 A, B, D, E와 README 초안

작업 루트: /Users/cracker/Developer/DNN/secant. Python은 `.venv/bin/python`. 한국어로 쓴다. 전문 용어는 처음 나올 때 한 줄 풀이(FRAMEWORK.md). 모든 수치는 결과 파일에서 스크립트로 뽑고 손으로 옮기지 않는다.

## 배경
`reports/REPORT_ko.md`의 부록 A, B, D, E가 "(작성 예정)"이다. 보고서 본문은 수정하지 말고, 부록 원고를 별도 파일로 만든다. 리드가 검토 후 삽입한다. 본문의 모델 이름 규칙(4.2절 표: 보고서 이름 ↔ 코드 이름)을 따른다. 표에는 보고서 이름을 쓰고 코드 이름은 괄호나 별도 열로만.

## 산출물 `reports/appendix_draft.md`
- **A. 재현.** 환경(Python, 주요 패키지 버전은 `.venv`에서 `pip freeze`로 확인, OS·장치), 디렉터리 지도(data/eval, src, scripts, results 주요 하위 폴더, reports), 단계별 재현 명령(측정 장치 P0, 최종 평가 `scripts/p3_final.py`, 6×3 비교 `scripts/stat_compare.py`, 독립 검증 `stat_compare_verify.py`, 세부 분해 `stat_breakdown.py`, 원천 분해 `w27_periodicity.py`, 보고서 그림 `report_figures.py`(W28이 만드는 중), 테스트 `pytest`). 명령은 실제 스크립트의 argparse와 환경변수(`SECANT_OPEN_EVAL`)를 확인해 적는다. 무거운 명령(학습 포함)은 예상 시간과 함께, 저장 점수만 읽는 명령과 구분한다. 결과 파일 지도(어떤 표/그림이 어떤 파일에서 나오는지, 본문 절 번호와 대응).
- **B. 세부 유형별 결과.** `results/stat_compare/breakdown/subtypes.json`에서 세부 유형 15개 × 7개 방식(Rolling Z-score, STL 잔차, Rolling Statistics, 통계 Hybrid, 예측 LSTM, LSTM 오토인코더, Hybrid) PR-AUC 표(소수 3자리, CI는 생략하고 원천 수 열). 이어서 사건 재현율 표. 표 아래 3~4문장으로 읽는 법(유형별 1위가 무엇인지).
- **D. 학습 이득 전체 표.** `results/p3/learning_gain.csv`를 보고서 이름으로 바꿔 탐지기 29개 × RQ1~4(차이와 95% CI, 소수 3자리). 표 위에 학습 이득 정의 한 문단(본문 5.3절과 같은 정의). 신뢰구간 하한이 0을 넘는 칸이 몇 개인지 스크립트로 세어 한 문장.
- **E. 실험 중 바로잡은 설계 문제.** `reports/RESULTS.md` 2절 표 + `.audit/v3-hillclimb.tsv`의 정정 행(W24 교차 검토 13건 중 보고서 해석에 영향 있는 것)을 합쳐 "단계, 발견, 고치지 않았다면, 조치" 표 하나. 중복 제거. 행마다 근거 파일.

## README 초안 `README_draft.md` (작업 루트)
제출 요건: 의존성과 실행 방법. 한국어 초안. 구성: 한 줄 소개, 요구 환경, 설치(`uv` 또는 pip, 고정 버전 파일이 없으면 `requirements.txt`를 `.venv` 기준으로 생성해 함께 제출 후보로 `requirements_draft.txt`에 저장), 데이터 준비(원본 데이터 위치와 다운로드/생성 명령 — `scripts/build_real_eval.py`, `inject_v3.py` 등 실제 존재하는 것만), 빠른 재현(저장 점수로 표·그림 재생성), 전체 재현(학습 포함), 결과 파일 지도, 테스트.

## 수정 범위
새 파일만: `reports/appendix_draft.md`, `README_draft.md`, `requirements_draft.txt`, 필요하면 `scripts/appendix_tables.py`. 기존 파일 수정 금지.

## 끝났다는 증거
위 파일들, 표 생성 스크립트 실행 로그, README의 "빠른 재현" 명령을 실제로 하나 이상 실행해 통과한 로그. 보고 메시지에 확인 못 한 항목(예: 원본 데이터 다운로드 URL)을 목록으로.
