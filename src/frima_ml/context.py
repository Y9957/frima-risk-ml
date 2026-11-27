"""v3 external context: weather and holidays as a short comment next to the risk level.

Bad numbers on a rainy week or a holiday are not always the store's fault. The
comment does not change the model's level; it tells the supervisor which
outside factors were present before they decide to intervene.
"""

from __future__ import annotations

import pandas as pd

# 2025-03 ~ 2025-08 public holidays (incl. substitute holidays and election day)
HOLIDAYS_2025 = {
    "2025-03-01", "2025-03-03", "2025-05-05", "2025-05-06",
    "2025-06-03", "2025-06-06", "2025-08-15",
}

RAIN_7D_MM = 30.0
TEMP_ANOMALY_C = 5.0


def weather_context(weather: pd.DataFrame) -> pd.DataFrame:
    """From daily (tm, sumRn, avgTa) build 7-day rain sum, 7d-vs-30d temperature gap and a holiday flag."""
    w = weather.copy()
    w["snapshot_date"] = pd.to_datetime(w["tm"]).dt.strftime("%Y-%m-%d")
    w = w.sort_values("snapshot_date").drop_duplicates("snapshot_date").reset_index(drop=True)
    rain = pd.to_numeric(w["sumRn"], errors="coerce").fillna(0.0)
    temp = pd.to_numeric(w["avgTa"], errors="coerce")
    w["rain_mm_7d"] = rain.rolling(7, min_periods=1).sum()
    t7 = temp.rolling(7, min_periods=3).mean()
    t30 = temp.rolling(30, min_periods=10).mean()
    w["temp_anomaly_7d"] = (t7 - t30).fillna(0.0)
    w["is_holiday"] = w["snapshot_date"].isin(HOLIDAYS_2025).astype(int)
    return w[["snapshot_date", "rain_mm_7d", "temp_anomaly_7d", "is_holiday"]]


def external_comment(risk_label: int, is_holiday: int, rain_7d: float, temp_anomaly: float) -> str:
    if risk_label == 0:
        return "특이한 외부 환경 요인은 관측되지 않았습니다."

    parts = []
    if is_holiday:
        parts.append("공휴일/연휴 수요 변동 구간으로 대응 부담이 증가할 수 있습니다")
    if rain_7d >= RAIN_7D_MM:
        parts.append(f"최근 7일간 강수량이 {rain_7d:.0f}mm로 우천 영향이 있었습니다")
    if abs(temp_anomaly) >= TEMP_ANOMALY_C:
        if temp_anomaly > 0:
            parts.append(f"최근 7일 평균 기온이 최근 30일 대비 +{temp_anomaly:.1f}℃로 높아 식자재 신선도·위생 관리에 주의가 필요합니다")
        else:
            parts.append(f"최근 7일 평균 기온이 최근 30일 대비 {temp_anomaly:.1f}℃ 낮아 배달·운영 난이도가 증가할 수 있습니다")

    if not parts:
        return "뚜렷한 외부 환경 요인은 없어, 점포 내부 요인을 먼저 확인하는 것을 권장합니다."
    tail = "운영 부담이 일부 관측됩니다." if risk_label == 1 else "운영 부담이 크게 관측되어 관리가 필요합니다."
    return " · ".join(parts) + f". {tail}"


def add_external_comment(cards: list[dict], weather: pd.DataFrame) -> list[dict]:
    ctx = weather_context(weather).set_index("snapshot_date")
    for card in cards:
        row = ctx.loc[card["snapshot_date"]] if card["snapshot_date"] in ctx.index else None
        if row is None:
            card["external_factor_comment"] = external_comment(card["risk_label"], 0, 0.0, 0.0)
            continue
        card["external_factor_comment"] = external_comment(
            card["risk_label"], int(row["is_holiday"]), float(row["rain_mm_7d"]), float(row["temp_anomaly_7d"])
        )
    return cards
