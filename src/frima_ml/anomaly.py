"""Anomaly cross-check: per-store Robust Z-score vs. Isolation Forest.

The classifier only finds what the labels already describe. To look for risk
signals the labels miss, two unsupervised checks run side by side:

* Robust Z-score flags a single indicator that jumps away from that store's
  own median (|z| >= threshold).
* Isolation Forest flags a combination of indicators that is unusual across
  all stores, even when no single value looks extreme.

Rows flagged by both are the strongest "potential risk" candidates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from .features import ROBUST_Z_METRICS

CASES = ["BOTH", "IF_ONLY", "Z_ONLY", "NORMAL"]


def robust_z(series: pd.Series) -> pd.Series:
    """0.6745 * (x - median) / MAD; all zeros when MAD is 0 (a flat indicator)."""
    med = np.nanmedian(series)
    mad = np.nanmedian(np.abs(series - med))
    if mad == 0 or np.isnan(mad):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return 0.6745 * (series - med) / mad


def add_robust_z(df: pd.DataFrame, metrics: list[str] = ROBUST_Z_METRICS, by: str = "store_id") -> pd.DataFrame:
    """Add rz_<metric> per store, plus the largest |z| and which metric produced it."""
    out = df.copy()
    rz_cols = []
    for m in metrics:
        col = f"rz_{m}"
        out[col] = out.groupby(by)[m].transform(robust_z)
        rz_cols.append(col)
    abs_rz = out[rz_cols].abs()
    out["robust_z_max_abs"] = abs_rz.max(axis=1)
    out["robust_z_top_metric"] = abs_rz.idxmax(axis=1).str.removeprefix("rz_")
    return out


def isolation_forest_scores(
    X: pd.DataFrame,
    contamination: float = 0.15,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (anomaly_score, flag). Higher score = more unusual; flag marks the top `contamination` share."""
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    X_scaled = RobustScaler().fit_transform(X)
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_scaled)
    score = -model.score_samples(X_scaled)
    threshold = np.quantile(score, 1 - contamination)
    return score, (score >= threshold).astype(int)


def classify_cases(if_flag: pd.Series | np.ndarray, rz_max_abs: pd.Series | np.ndarray, z_threshold: float = 3.0) -> np.ndarray:
    if_hit = np.asarray(if_flag) == 1
    z_hit = np.asarray(rz_max_abs) >= z_threshold
    return np.select(
        [if_hit & z_hit, if_hit & ~z_hit, ~if_hit & z_hit],
        ["BOTH", "IF_ONLY", "Z_ONLY"],
        default="NORMAL",
    )


def cross_check(
    df: pd.DataFrame,
    features: list[str],
    contamination: float = 0.15,
    z_threshold: float = 3.0,
) -> pd.DataFrame:
    """Run both checks and return the frame with scores, flags and an anomaly_case column."""
    out = add_robust_z(df)
    out["anomaly_score_if"], out["anomaly_flag_if"] = isolation_forest_scores(out[features], contamination)
    out["anomaly_case"] = classify_cases(out["anomaly_flag_if"], out["robust_z_max_abs"], z_threshold)
    return out


def case_counts(df: pd.DataFrame) -> dict[str, int]:
    counts = df["anomaly_case"].value_counts()
    return {c: int(counts.get(c, 0)) for c in CASES}
