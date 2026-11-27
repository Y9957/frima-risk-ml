"""Feature schema shared by the generator, the anomaly checks and the classifier.

Column names match the daily store snapshot table used in the FRIMA service
(`store_feature_snapshot`), so the code here reads the same CSV layout.
"""

KEYS = ["store_id", "snapshot_date"]
LABEL = "risk_label"

LEVELS = {0: "NORMAL", 1: "WATCHLIST", 2: "RISK"}

# v1: POS + QSC indicators (15 features)
POS_FEATURES = [
    "sales_avg_7d",
    "order_growth_7d",
    "aov_growth_7d",
    "margin_rate_diff_7d",
    "sales_volatility_7d",
    "sales_vs_store_avg",
]
QSC_FEATURES = [
    "last_qsc_total_score",
    "days_since_last_qsc",
    "qsc_diff_prev",
    "hygiene_risk_score",
    "service_risk_score",
    "quality_risk_score",
    "quality_diff_prev",
    "safety_risk_score",
    "safety_diff_prev",
]
V1_FEATURES = POS_FEATURES + QSC_FEATURES

# v2: operating context (visits, actions, events) on top of v1
OPS_FEATURES = [
    "prev_qsc_total_score",
    "days_since_last_visit",
    "open_action_cnt",
    "overdue_action_cnt",
    "action_completion_rate_30d",
    "days_since_last_action",
    "neg_event_cnt_30d",
    "risk_event_cnt_30d",
    "sales_drop_event_cnt_30d",
    "inspection_drop_event_cnt_30d",
]
V2_FEATURES = V1_FEATURES + OPS_FEATURES

# Indicators checked one by one with the per-store Robust Z-score
ROBUST_Z_METRICS = POS_FEATURES + ["last_qsc_total_score", "days_since_last_qsc"]

FEATURE_LABEL_KR = {
    "sales_avg_7d": "7일 평균 매출",
    "order_growth_7d": "주문수 증감률(7일)",
    "aov_growth_7d": "객단가 변화(7일)",
    "margin_rate_diff_7d": "마진율 변화(7일)",
    "sales_volatility_7d": "매출 변동성(7일)",
    "sales_vs_store_avg": "점포 평균 대비 매출",
    "last_qsc_total_score": "최근 QSC 총점",
    "days_since_last_qsc": "QSC 점검 공백",
    "qsc_diff_prev": "QSC 총점 변화",
    "hygiene_risk_score": "위생 취약",
    "service_risk_score": "서비스 취약",
    "quality_risk_score": "품질 취약",
    "quality_diff_prev": "품질 점수 변화",
    "safety_risk_score": "안전 취약",
    "safety_diff_prev": "안전 점수 변화",
    "prev_qsc_total_score": "직전 QSC 총점",
    "days_since_last_visit": "방문 공백",
    "open_action_cnt": "미완료 조치 누적",
    "overdue_action_cnt": "기한초과 조치",
    "action_completion_rate_30d": "조치 완료율(30일)",
    "days_since_last_action": "조치 공백",
    "neg_event_cnt_30d": "부정 이벤트 누적",
    "risk_event_cnt_30d": "위험 이벤트 누적",
    "sales_drop_event_cnt_30d": "매출 급락 반복",
    "inspection_drop_event_cnt_30d": "점검 점수 급락",
}

ACTION_GUIDE_KR = {
    "NORMAL": "정상 범위입니다. 모니터링을 유지하세요.",
    "WATCHLIST": "주의 단계입니다. 원인 점검 및 단기 추적을 권장합니다.",
    "RISK": "위험 단계입니다. 우선 점검 및 즉시 조치를 권장합니다.",
}


def label_kr(feature: str) -> str:
    return FEATURE_LABEL_KR.get(feature, feature)
