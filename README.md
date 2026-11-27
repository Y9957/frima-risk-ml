# FRIMA Risk ML — 가맹점 위험 진단 모델

> KT AIVLE School 8기 Big Project **FRIMA (Franchise RIsk Management AI System)** 에서
> 제가 맡은 **더미데이터 생성 · LightGBM 위험 분류 · SHAP 판정 근거 · Isolation Forest 이상탐지 · 백엔드 배포** 부분을, 누구나 실행해 볼 수 있게 다시 정리한 저장소입니다.
> 팀 서비스 전체 코드(웹·백엔드·에이전트)는 [팀 저장소](https://github.com/jiyoung456/Franchise-Management-System)에 있습니다.
> Big Project 우수상 (2026.03)

프랜차이즈 본사는 가맹점이 많아질수록 어느 매장부터 챙겨야 하는지 판단하기 어려워집니다.
FRIMA는 매장별 POS·QSC 점검·운영 기록을 하루 단위 스냅샷으로 모아 **정상 / 주의 / 위험 3단계로 분류**하고,
**왜 그 등급인지 근거**와 **라벨이 놓치는 이상 신호**를 함께 보여주는 서비스입니다.

```mermaid
flowchart LR
    A[일별 점포 스냅샷<br/>POS · QSC · 운영 25개 지표] --> B[LightGBM<br/>3단계 위험 분류]
    B --> C[SHAP Top3<br/>판정 근거 카드]
    C --> D[외부 요인 코멘트<br/>날씨 · 공휴일]
    A --> E[Robust Z-score<br/>점포별 단일 지표 급변]
    A --> F[Isolation Forest<br/>다변량 구조적 이상]
    E --> G{교차 검증}
    F --> G
    G --> H[잠재 위험 후보]
```

## 내가 한 일

| 구분 | 내용 | 원본 |
|---|---|---|
| 더미데이터 생성 | 실데이터가 없는 상황에서 정상·위험 조건을 정의하고 학습용 더미데이터 10만 건을 생성해 PostgreSQL에 적재 | 생성 코드 미보존 → `synthetic.py`로 재작성 |
| 위험 분류 | LightGBM 3단계 분류 학습(v1: POS·QSC 15개 지표, v2: 운영 지표 10개 추가), 모델·피처 스키마 저장 | `notebooks/original/v1_final.ipynb`, `v2_final.ipynb` |
| 판정 근거 (SHAP) | SHAP TreeExplainer로 점포별 Top3 위험 요인 추출, 한글 라벨·근거 문장을 붙인 리스크 카드(JSONL) 생성 | 같은 노트북 |
| 이상탐지 | Isolation Forest 구현, 팀원의 Robust Z-score 결과와 교차 비교해 잠재 위험 후보 도출 | `notebooks/original/isolationforest.ipynb` |
| 외부 요인 (v3) | 기상청 날씨(7일 강수 누적·기온 편차)·공휴일 기반 외부 요인 코멘트 | `notebooks/original/v3_final.ipynb` |
| 배포 | 백엔드 멀티스테이지 Dockerfile, GitHub Actions(GHCR 빌드·푸시 → EC2 `docker compose` 배포), 인프라 문서, `store_risk` 테이블 마이그레이션 | [팀 저장소](https://github.com/jiyoung456/Franchise-Management-System/commits?author=Y9957) |

**Robust Z-score, Gemini 브리핑 에이전트, 웹 서비스는 팀원들의 작업입니다.**
이 저장소의 Robust Z-score(`anomaly.py`)는 Isolation Forest 교차 비교를 실행하기 위해 같은 방식으로 다시 구현한 것입니다.

## 데이터에 대해

FRIMA는 실제 가맹점 데이터를 받을 수 없어, 제가 정상·위험 조건을 정의해 만든 **더미데이터**로 개발했습니다.
당시 생성 코드는 남아 있지 않아서, 이 저장소에는 **같은 스키마의 합성 데이터 생성기**(`synthetic.py`)를 새로 작성했습니다.
아래 결과는 모두 이 합성 데이터에서 나온 것이며, 실제 매장 성과를 뜻하지 않습니다.

생성기는 점포마다 보이지 않는 위험도 r(t)를 두고, 지표와 라벨을 모두 r(t)에 잡음을 섞어 만듭니다.
라벨에는 실제 운영 판단처럼 **문턱값 규칙**(방문 공백 > 14일 & 기한초과 조치 ≥ 2건 등)과
**몇 주씩 이어지는 판정 잡음**을 넣어, 모델이 규칙을 그대로 외워 100%가 나오지 않게 했습니다.

## 결과 (합성 데이터 200개 점포 × 184일 = 36,800행, seed 42)

### 1. 평가 방식이 결론을 바꾼다

같은 점포의 하루 차이 스냅샷은 거의 똑같습니다. **행 단위 무작위 분할**을 하면 그 쌍둥이 행이 학습·검증에 나뉘어 들어가,
검증 점수가 "처음 보는 매장을 맞히는 능력"이 아니라 "본 매장을 기억하는 능력"을 재게 됩니다.

| 모델 | 지표 | 행 무작위 분할 정확도 | **점포 단위 분할** 정확도 | 점포 단위 RISK 재현율 |
|---|---|---:|---:|---:|
| Logistic Regression | v1 (15개) | 0.7186 | 0.7515 | 0.5827 |
| LightGBM | v1 (15개) | **0.8243** | 0.7395 | 0.5701 |
| Logistic Regression | v2 (25개) | 0.7462 | **0.7781** | 0.6512 |
| LightGBM | v2 (25개) | **0.8255** | 0.7728 | 0.6491 |

- 행 무작위 분할에서는 LightGBM이 로지스틱 회귀보다 **약 8~11%p 높아 보이지만**, 점포 단위로 나누면 그 차이가 사라집니다.
  LightGBM이 점포마다 이어지는 판정 패턴을 외운 만큼 점수가 부풀려진 것입니다.
- 운영 지표(v2)를 더하면 점포 단위 분할에서도 정확도가 **+2.7~3.3%p**, RISK 재현율이 **+7~8%p** 오릅니다. 이건 실제 정보가 늘어난 효과입니다.
- 원 프로젝트의 v1 노트북도 행 단위 무작위 분할을 썼습니다(정확도 0.7025). 이 저장소에서는 기본 평가를 **점포 단위 분할**(`GroupShuffleSplit`)로 바꿨습니다.

### 2. 판정 근거 카드

점포별 최신 스냅샷마다 등급, 권장 행동, **그 등급을 뒷받침하는 SHAP 상위 요인**, 외부 요인 코멘트를 JSON으로 만듭니다.

```json
{
  "store_id": 11, "snapshot_date": "2025-08-31",
  "risk_level": "RISK",
  "action_guide": "위험 단계입니다. 우선 점검 및 즉시 조치를 권장합니다.",
  "top_factors": [
    {"rank": 1, "feature_label": "조치 완료율(30일)", "value": 0.37, "shap_value": 1.7306},
    {"rank": 2, "feature_label": "최근 QSC 총점",     "value": 66.0, "shap_value": 0.6918},
    {"rank": 3, "feature_label": "기한초과 조치",     "value": 1.0,  "shap_value": 0.6277}
  ],
  "summary_text": "RISK 판정 주요 요인: 조치 완료율(30일), 최근 QSC 총점",
  "external_factor_comment": "뚜렷한 외부 환경 요인은 없어, 점포 내부 요인을 먼저 확인하는 것을 권장합니다."
}
```

원본 노트북은 |SHAP|이 큰 순서로 요인을 고르고 양수면 "위험↑"로 표시했습니다.
하지만 SHAP 값은 **예측된 등급 쪽으로 미는 정도**라서, NORMAL 판정 카드에도 "위험↑"가 붙는 문제가 있었습니다.
여기서는 예측 등급을 **뒷받침하는(양수) 요인만** 골라 카드에 싣도록 고쳤습니다.

### 3. 이상탐지 교차 검증

| 구분 | 행 수 | 그중 실제 RISK 라벨 비율 |
|---|---:|---:|
| 둘 다 탐지 (IF + Z) | 1,524 | **58.4%** |
| Isolation Forest만 | 3,996 | 39.1% |
| Robust Z-score만 | 2,150 | 20.0% |
| 정상 | 29,130 | 9.2% |

두 방법이 **함께 잡은 구간에 위험 라벨이 정상 구간보다 약 6배 몰립니다.**
Robust Z는 "한 지표가 그 점포 평소보다 튄 날"을, Isolation Forest는 "개별 값은 평범해도 조합이 드문 날"을 잡기 때문에,
둘이 겹치는 구간을 우선 점검 후보로 두었습니다. (원 프로젝트: 15,640행 중 IF만 1,395 / Z만 2,830 / 동시 951건)

## 설계하며 내린 판단

- **AI 제안값을 그대로 쓰지 않음** — Isolation Forest의 `contamination` 초기값을 생성형 AI에게 제안받아 적용했더니,
  잠재 위험 탐색이라는 목적에 비해 이상 후보가 너무 적게 잡혔습니다. 점수 분포와 탐지 결과를 직접 보며 **상위 15%**로 조정했습니다.
- **단일 모델 출력만 믿지 않음** — 지도학습 분류기는 라벨에 있는 위험만 찾습니다. 라벨과 독립적인 두 이상탐지 결과를 겹쳐 봐서
  분류기가 놓치는 신호를 따로 볼 수 있게 했습니다.
- **점수보다 이유** — 현장 담당자에게는 등급보다 "무엇을 먼저 확인해야 하는지"가 필요합니다. 그래서 SHAP 값을 그대로 보여주지 않고,
  지표마다 한글 라벨과 근거 문장을 붙여 카드에서 바로 읽히게 했습니다.
- **외부 요인은 등급을 바꾸지 않음** — 장마·폭염·연휴 주간의 지표 하락을 점포 책임으로 오판하지 않도록,
  날씨·공휴일 정보는 등급 대신 **설명 코멘트**로만 붙였습니다.

## 실행

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   /   macOS·Linux: source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                          # 테스트 9개
PYTHONPATH=src python -m frima_ml.pipeline --out outputs   # 전체 파이프라인 (약 15초)
```

Windows PowerShell에서는 `$env:PYTHONPATH='src'; python -m frima_ml.pipeline --out outputs` 로 실행합니다.

`outputs/`에 생기는 파일:

| 파일 | 내용 |
|---|---|
| `summary.json` | 모델 비교 표, 이상탐지 건수, 예시 카드 |
| `classification_report_lgbm_v2_store.txt` | 점포 단위 분할 LightGBM v2 상세 지표 |
| `risk_cards.jsonl` | 점포별 판정 근거 카드 200개 |
| `anomaly_cases.csv` | 이상 후보 행과 유형(BOTH / IF_ONLY / Z_ONLY) |
| `synthetic_snapshots.csv` | 생성된 합성 스냅샷 |

## 구조

```
src/frima_ml/
  features.py    지표 스키마, 한글 라벨, 등급별 권장 행동
  synthetic.py   합성 스냅샷 · 날씨 생성기 (원본 더미데이터와 같은 컬럼)
  model.py       LightGBM / 로지스틱 회귀, 점포 단위 분할 평가, SHAP 근거 카드
  anomaly.py     Robust Z-score, Isolation Forest, 교차 분류
  context.py     날씨 · 공휴일 외부 요인 코멘트 (v3)
  pipeline.py    전체 실행
notebooks/original/   프로젝트 당시 원본 노트북 — LightGBM·SHAP·Isolation Forest·외부 요인 (Colab, 더미데이터 기준 출력 포함)
tests/                단위 · 통합 테스트
```

## 한계

- 모든 수치는 합성 데이터 결과입니다. 실제 가맹점 데이터에서의 성능은 검증하지 못했습니다.
- 원본 v2 노트북은 학습에 쓴 데이터로 그대로 예측해 분포만 확인했기 때문에, v2의 일반화 성능 수치는 원 프로젝트에 없습니다.
  위 표의 v2 결과는 이 저장소에서 다시 측정한 값입니다.
- 원본 노트북은 Colab에서 팀 데이터 파일을 업로드해 실행한 기록이라, 데이터 파일 없이 그대로 다시 실행되지는 않습니다.

## Stack

Python · pandas · scikit-learn · LightGBM · SHAP · pytest · GitHub Actions
(팀 서비스: Spring Boot · Next.js · FastAPI · LangGraph · PostgreSQL · AWS EC2/RDS · Docker)
