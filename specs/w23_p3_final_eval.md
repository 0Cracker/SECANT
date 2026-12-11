Task W23: PLAN_v3 P3 최종 평가 (한 번만 실행)

먼저 읽어라 (상대 경로 기준 /Users/cracker/Developer/DNN/secant): reports/PREREG_v3.md (전체, 특히 마지막 "후보 고정" 절), reports/PLAN_v3.md (2.1~2.3), reports/w16_harness.md, reports/w18_fusion.md, scripts/hc_measure.py, scripts/fusion_v3.py, scripts/fusion_v3_headroom.py, data/eval/synth_eval2/LOCK.json, reports/eda_real_eval.md.

잠금 확인: 실행 전에 reports/PREREG_v3.md 의 SHA-256이 1d012460a55046e7ee20b2867ec4fb0cac6b5ec09b06020a6362ff9920a4833c 인지, synth_eval2 파일 지문이 LOCK.json과 같은지 확인하고 결과에 기록하라. 다르면 실행하지 말고 ask.

## 할 일
1. 평가 실행기 scripts/p3_final.py 를 만든다. 측정 정의는 hc_measure/fusion_v3의 함수를 재사용한다. 새 평가 로직을 만들지 않는다. PREREG에 적힌 짝 부트스트랩 CI(시드 0, 1,000회)와 짝 순열 p값(원천 15개 이하면 전수, 아니면 10,000회), Holm 보정(주 검정 12건에 한 번), 판정 문구 규칙을 구현한다.
2. 실행 전에 개발셋에서 p3_final.py를 돌려(dry run, --dataset synth_dev2) 기존 hc_measure/fusion_v3 결과와 같은 수치가 나오는지 확인한다. 이 확인이 통과해야 평가셋을 연다.
3. SECANT_OPEN_EVAL=1 로 synth_eval2, real_nab, real_microsoft 에서 PREREG의 모델 전부(후보, 기준, 보조 목록, fuse_fisher 구성원)를 seed 0,1,2로 학습·점수화하고, 원점수를 results/scores/synth_eval2/, results/scores/real_nab_v3/, results/scores/real_microsoft_v3/ 에 저장한다. 실제 자료의 학습·검증 분할은 기존 real 평가 계약을 그대로 쓴다.
4. 주 검정 12건 표, 보조 표 전부를 results/p3/ 에 JSON·CSV로 저장한다.
5. 평가를 한 번 실행한 뒤에는 설정을 바꿔 다시 실행하지 않는다. 버그를 찾으면 고치지 말고 ask로 보고한다(무엇이, 어떤 수치에 영향).

## 보고서 reports/p3_final.md
결론 5줄(RQ1~4 + 표현 효과) → 잠금 확인 → 주 검정 12건 표(후보, 기준, 후보 값, 기준 값, 차이와 95% CI, p, Holm p, 판정 문구) → 개발셋 대비 평가셋에서 결론이 유지됐는지 RQ별 한 줄 → 보조 표(학습 이득 전체, 메아리, 정상 오탐, 같은 오탐 예산 재현율, 관문 통과 사건 PR-AUC, VUS-PR, NAB 공식 구간, 실제 자료 모델별 PR-AUC) → 남은 문제. 판정 문구는 PREREG 규칙만 쓴다. 완결 문장, 처음 나오는 용어 풀이와 예시, 한국어.

편집 범위: scripts/p3_final.py, tests/ 추가, results/p3/, results/scores/ 아래 새 폴더, reports/p3_final.md. src/ 는 수정하지 않는다(필요하면 ask). reports/PREREG_v3.md, PLAN_v3.md, data/ 수정 금지.
완료 증거: pytest 전체, 잠금 확인 로그, dev dry run 일치 로그, 결과 JSON. worker_done에 주 검정 12건의 차이·CI·Holm p·판정 문구를 한 줄씩.
판단이 필요하면 ask.
Placement: this machine (local), the user named it.
