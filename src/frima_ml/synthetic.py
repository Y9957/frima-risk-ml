"""Synthetic store snapshots with the same schema as the FRIMA training data.

The FRIMA service had no real franchise data, so the team trained on generated
data. The original generator was not kept, so this module re-creates one for
the portfolio: every row here is synthetic and no real store is described.

Each store gets a hidden risk level r(t) in [0, 1] that drifts day by day and
occasionally jumps (a "shock" such as a bad inspection period). POS, QSC and
operating indicators are derived from r(t) plus noise, and the label is a noisy
cut of r(t). Because the label is not a fixed rule over the features, the
classifier cannot reach 100% and the evaluation numbers mean something.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import KEYS, LABEL, V2_FEATURES


def _latent_risk(rng: np.random.Generator, days: int) -> np.ndarray:
    base = rng.beta(2.0, 5.0)  # most stores start healthy
    r = np.empty(days)
    level = base
    shock = 0.0
    for t in range(days):
        if rng.random() < 0.015:  # a shock lasts a few weeks and fades
            shock = max(shock, rng.uniform(0.25, 0.6))
        shock *= 0.95
        level = 0.97 * level + 0.03 * base + rng.normal(0.0, 0.02)
        r[t] = np.clip(level + shock, 0.0, 1.0)
    return r


def _store_frame(rng: np.random.Generator, store_id: int, dates: pd.DatetimeIndex) -> pd.DataFrame:
    days = len(dates)
    r = _latent_risk(rng, days)

    # ---- POS ----
    base_sales = rng.lognormal(np.log(3_500_000), 0.35)
    daily_sales = base_sales * (1.0 - 0.35 * r) * (1.0 + rng.normal(0.0, 0.06, days))
    base_aov = rng.normal(18_000, 1_500)
    daily_aov = base_aov * (1.0 - 0.06 * r) * (1.0 + rng.normal(0.0, 0.04, days))
    daily_orders = daily_sales / daily_aov
    sales = pd.Series(daily_sales)
    orders = pd.Series(daily_orders)
    sales_7d = sales.rolling(7, min_periods=1).mean()
    orders_7d = orders.rolling(7, min_periods=1).mean()
    aov_7d = sales_7d / orders_7d

    df = pd.DataFrame({"store_id": store_id, "snapshot_date": dates})
    df["sales_avg_7d"] = sales_7d.round(1)
    df["order_growth_7d"] = orders_7d.pct_change(7).fillna(0.0).round(4)
    df["aov_growth_7d"] = aov_7d.pct_change(7).fillna(0.0).round(4)
    df["margin_rate_diff_7d"] = (rng.normal(0.0, 0.01, days) - 0.03 * r).round(4)
    df["sales_volatility_7d"] = (
        sales.rolling(7, min_periods=2).std().fillna(0.0) / sales_7d
    ).round(4)
    df["sales_vs_store_avg"] = (sales_7d / sales_7d.mean()).round(4)

    # ---- QSC inspections every 14-35 days ----
    inspect_days = [0]
    while inspect_days[-1] < days:
        inspect_days.append(inspect_days[-1] + int(rng.integers(14, 36)))
    total = np.zeros(days, dtype=int)
    prev_total = np.zeros(days, dtype=int)
    since = np.zeros(days, dtype=int)
    area = {k: np.zeros(days, dtype=int) for k in ["hygiene", "service", "quality", "safety"]}
    area_prev = {k: np.zeros(days, dtype=int) for k in area}
    last_total, last_area = 95, {k: 0 for k in area}
    previous_total, previous_area = 95, {k: 0 for k in area}
    last_day = 0
    weights = {k: rng.uniform(0.5, 1.5) for k in area}
    for t in range(days):
        if t in inspect_days:
            previous_total, previous_area = last_total, dict(last_area)
            last_total = int(np.clip(round(96 - 30 * r[t] + rng.normal(0, 4)), 40, 100))
            for k in area:
                last_area[k] = int(np.clip(round(5 * r[t] * weights[k] + abs(rng.normal(0, 0.8))), 0, 10))
            last_day = t
        total[t], prev_total[t], since[t] = last_total, previous_total, t - last_day
        for k in area:
            area[k][t] = last_area[k]
            area_prev[k][t] = last_area[k] - previous_area[k]
    df["last_qsc_total_score"] = total
    df["days_since_last_qsc"] = since
    df["qsc_diff_prev"] = total - prev_total
    df["hygiene_risk_score"] = area["hygiene"]
    df["service_risk_score"] = area["service"]
    df["quality_risk_score"] = area["quality"]
    df["quality_diff_prev"] = area_prev["quality"]
    df["safety_risk_score"] = area["safety"]
    df["safety_diff_prev"] = area_prev["safety"]
    df["prev_qsc_total_score"] = prev_total

    # ---- operations: supervisor visits, corrective actions, events ----
    visit_gap = np.zeros(days, dtype=int)
    gap = int(rng.integers(0, 10))
    for t in range(days):
        if rng.random() < 0.08 + 0.1 * r[t]:  # risky stores get visited more
            gap = 0
        visit_gap[t] = gap
        gap += 1
    df["days_since_last_visit"] = visit_gap

    opened = rng.random(days) < 0.02 + 0.12 * r
    open_cnt = pd.Series(opened.astype(int)).rolling(21, min_periods=1).sum()
    done_rate = np.clip(0.9 - 0.6 * r + rng.normal(0, 0.1, days), 0, 1)
    df["open_action_cnt"] = (open_cnt * (1 - done_rate)).round().astype(int)
    df["overdue_action_cnt"] = (df["open_action_cnt"] * np.clip(r + rng.normal(0, 0.1, days), 0, 1)).round().astype(int)
    df["action_completion_rate_30d"] = done_rate.round(3)
    last_action = np.zeros(days, dtype=int)
    gap = 0
    for t in range(days):
        gap = 0 if opened[t] else gap + 1
        last_action[t] = gap
    df["days_since_last_action"] = last_action

    def events_30d(rate: np.ndarray) -> np.ndarray:
        hits = rng.random(days) < rate
        return pd.Series(hits.astype(int)).rolling(30, min_periods=1).sum().astype(int).to_numpy()

    df["neg_event_cnt_30d"] = events_30d(0.01 + 0.08 * r)
    df["risk_event_cnt_30d"] = events_30d(0.005 + 0.06 * r**2)
    df["sales_drop_event_cnt_30d"] = events_30d(0.005 + 0.05 * r)
    df["inspection_drop_event_cnt_30d"] = events_30d(0.003 + 0.03 * r)

    # ---- label ----
    # Threshold rules a supervisor would apply on top of the overall trend.
    # They are non-linear (they only kick in past a cut-off or in combination),
    # which is where a tree model has an edge over a linear one.
    neglect = ((df["days_since_last_visit"] > 14) & (df["overdue_action_cnt"] >= 2)).to_numpy()
    stale_qsc = (df["days_since_last_qsc"] > 28).to_numpy()
    unstable = ((df["sales_volatility_7d"] > 0.07) & (df["order_growth_7d"] < -0.05)).to_numpy()
    score = r + 0.18 * neglect + 0.06 * stale_qsc + 0.12 * unstable
    # Label noise persists for weeks (a store judged "watch" stays judged so for a while),
    # so neighbouring days of one store share it. A random row split leaks this.
    noise = np.empty(days)
    e = rng.normal(0.0, 0.08)
    for t in range(days):
        e = 0.9 * e + rng.normal(0.0, 0.035)
        noise[t] = e
    noisy = score + noise
    df[LABEL] = np.select([noisy >= 0.58, noisy >= 0.34], [2, 1], default=0)
    df["_latent_risk"] = r.round(4)
    return df


def generate_snapshots(
    n_stores: int = 200,
    start: str = "2025-03-01",
    days: int = 184,
    seed: int = 42,
) -> pd.DataFrame:
    """Return one row per store per day with V2 features, the label and the hidden risk."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    frames = [_store_frame(rng, store_id, dates) for store_id in range(1, n_stores + 1)]
    df = pd.concat(frames, ignore_index=True)
    df["snapshot_date"] = df["snapshot_date"].dt.strftime("%Y-%m-%d")
    return df[KEYS + V2_FEATURES + [LABEL, "_latent_risk"]]


def generate_weather(start: str = "2025-03-01", days: int = 184, seed: int = 7) -> pd.DataFrame:
    """Daily rain and mean temperature in the layout of the KMA ASOS export (tm, sumRn, avgTa)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=days, freq="D")
    doy = dates.day_of_year.to_numpy()
    seasonal = 13 - 14 * np.cos(2 * np.pi * (doy - 15) / 365)
    temp = seasonal + rng.normal(0, 2.5, days)
    heatwave = (doy > 195) & (doy < 215)
    temp[heatwave] += 6
    rain = np.where(rng.random(days) < 0.25, rng.gamma(1.5, 12, days), 0.0)
    monsoon = (doy > 175) & (doy < 205)
    rain[monsoon] *= 2.5
    return pd.DataFrame({"tm": dates.strftime("%Y-%m-%d"), "sumRn": rain.round(1), "avgTa": temp.round(1)})
