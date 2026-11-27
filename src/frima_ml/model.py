"""3-level risk classifier (NORMAL / WATCHLIST / RISK) and SHAP explanation cards.

Snapshots of the same store on neighbouring days are almost identical. A random
row split puts those near-copies on both sides, so the validation score mostly
measures memorisation. `split="store"` keeps every store entirely in train or
in validation, which is the setting that matches "a new store comes in".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ACTION_GUIDE_KR, LABEL, LEVELS, label_kr


def make_lgbm(random_state: int = 42) -> LGBMClassifier:
    return LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=random_state,
        verbose=-1,
    )


def make_logreg() -> object:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def split(df: pd.DataFrame, how: str = "store", test_size: float = 0.2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(df))
    if how == "store":
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, va = next(gss.split(idx, groups=df["store_id"]))
        return tr, va
    if how == "random":
        tr, va = train_test_split(idx, test_size=test_size, random_state=seed, stratify=df[LABEL])
        return tr, va
    raise ValueError(f"unknown split: {how}")


@dataclass
class EvalResult:
    name: str
    split: str
    accuracy: float
    macro_f1: float
    risk_recall: float
    report: str

    def as_dict(self) -> dict:
        return {
            "model": self.name,
            "split": self.split,
            "accuracy": round(self.accuracy, 4),
            "macro_f1": round(self.macro_f1, 4),
            "risk_recall": round(self.risk_recall, 4),
        }


def evaluate(model, df: pd.DataFrame, features: list[str], name: str, how: str = "store", seed: int = 42) -> tuple[object, EvalResult]:
    tr, va = split(df, how=how, seed=seed)
    X, y = df[features], df[LABEL].astype(int)
    model.fit(X.iloc[tr], y.iloc[tr])
    pred = model.predict(X.iloc[va])
    y_va = y.iloc[va]
    report = classification_report(y_va, pred, digits=4, target_names=[LEVELS[i] for i in range(3)])
    risk_recall = float(((pred == 2) & (y_va == 2)).sum() / max((y_va == 2).sum(), 1))
    return model, EvalResult(
        name=name,
        split=how,
        accuracy=float(accuracy_score(y_va, pred)),
        macro_f1=float(f1_score(y_va, pred, average="macro")),
        risk_recall=risk_recall,
        report=report,
    )


def _class_shap(shap_values, cls: int) -> np.ndarray:
    """Return (n_samples, n_features) SHAP values for one class across shap versions."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[cls])
    arr = np.asarray(shap_values)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr[:, :, cls]
    if arr.ndim == 3 and arr.shape[1] == 3:
        return arr[:, cls, :]
    raise ValueError(f"unexpected SHAP shape: {arr.shape}")


def top_factors(model: LGBMClassifier, X: pd.DataFrame, k: int = 3) -> list[list[dict]]:
    """For each row, the k features that pushed hardest toward the predicted class.

    A SHAP value for class c is positive when the feature moves the prediction
    toward c. So "why is this store RISK" (or NORMAL) is answered by the largest
    positive values for the predicted class, not by the largest absolute values:
    a large negative value argues against the level shown on the card.
    """
    pred = model.predict(X)
    values = shap.TreeExplainer(model).shap_values(X)
    per_class = {c: _class_shap(values, c) for c in range(3)}
    out = []
    for i, cls in enumerate(pred):
        sv = per_class[int(cls)][i]
        order = [j for j in np.argsort(sv)[::-1][:k] if sv[j] > 0]
        out.append([
            {
                "rank": r + 1,
                "feature": X.columns[j],
                "feature_label": label_kr(X.columns[j]),
                "value": round(float(X.iat[i, j]), 4),
                "shap_value": round(float(sv[j]), 4),
            }
            for r, j in enumerate(order)
        ])
    return out


def risk_cards(model: LGBMClassifier, latest: pd.DataFrame, features: list[str]) -> list[dict]:
    """One card per store (its latest snapshot): level, guide, and SHAP top-3 reasons."""
    X = latest[features]
    pred = model.predict(X)
    factors = top_factors(model, X)
    cards = []
    for (_, row), cls, top in zip(latest.iterrows(), pred, factors):
        level = LEVELS[int(cls)]
        cards.append({
            "store_id": int(row["store_id"]),
            "snapshot_date": str(row["snapshot_date"]),
            "risk_label": int(cls),
            "risk_level": level,
            "action_guide": ACTION_GUIDE_KR[level],
            "top_factors": top,
            "summary_text": (
                f"{level} 판정 주요 요인: " + ", ".join(f["feature_label"] for f in top[:2])
                if top else f"{level} 판정: 두드러진 단일 요인 없음"
            ),
        })
    return cards
