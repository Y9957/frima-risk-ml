# 원본 노트북

Big Project 진행 당시(2025.12 ~ 2026.02) Google Colab에서 작성·실행한 노트북을 그대로 보관했습니다.
출력은 더미데이터 기준이며, 데이터 파일은 포함하지 않았습니다.

| 파일 | 내용 |
|---|---|
| `v1_final.ipynb` | LightGBM v1 (POS·QSC 15개 지표) 학습·평가, SHAP 중요도·waterfall, 점포별 Top3 요인 리스크 카드 JSONL, 모델 저장 |
| `v2_final.ipynb` | LightGBM v2 (운영 지표 추가) 학습, 예측 분포 점검, SHAP Top3, 운영 지표 한글 라벨·근거 문장, 리스크 카드 JSONL |
| `v3_final.ipynb` | 날씨(7일 강수 누적·기온 편차)·공휴일 기반 외부 요인 코멘트 생성 |
| `isolationforest.ipynb` | Isolation Forest 이상 점수, 팀원의 Robust Z-score 결과와 교차 비교 (IF만 1,395 / Z만 2,830 / 동시 951건) |

정리된 실행 코드는 `src/frima_ml/`에 있습니다.
