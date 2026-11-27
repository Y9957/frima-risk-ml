"""End-to-end run on synthetic data: generate -> classify -> explain -> anomaly cross-check.

    python -m frima_ml.pipeline --out outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import anomaly, context, model, synthetic
from .features import LABEL, V1_FEATURES, V2_FEATURES


def run(n_stores: int, days: int, seed: int, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)

    df = synthetic.generate_snapshots(n_stores=n_stores, days=days, seed=seed)
    weather = synthetic.generate_weather(days=days)
    df.drop(columns=["_latent_risk"]).to_csv(out / "synthetic_snapshots.csv", index=False)
    print(f"[data] {len(df):,} rows, {df['store_id'].nunique()} stores, label share "
          f"{df[LABEL].value_counts(normalize=True).sort_index().round(3).to_dict()}")

    # 1) classification: baseline vs LightGBM, v1 vs v2 features, store split vs random split
    results = []
    for features, tag in [(V1_FEATURES, "v1"), (V2_FEATURES, "v2")]:
        for how in ["store", "random"]:
            _, r = model.evaluate(model.make_logreg(), df, features, f"LogisticRegression ({tag})", how, seed)
            results.append(r)
            _, r = model.evaluate(model.make_lgbm(seed), df, features, f"LightGBM ({tag})", how, seed)
            results.append(r)
    for r in results:
        print(f"[model] {r.name:<28} split={r.split:<6} acc={r.accuracy:.4f} "
              f"macroF1={r.macro_f1:.4f} RISK recall={r.risk_recall:.4f}")
    best = next(r for r in results if r.name == "LightGBM (v2)" and r.split == "store")
    (out / "classification_report_lgbm_v2_store.txt").write_text(best.report, encoding="utf-8")

    # 2) explanation cards from a model trained on all stores
    final = model.make_lgbm(seed).fit(df[V2_FEATURES], df[LABEL])
    latest = df.sort_values("snapshot_date").groupby("store_id").tail(1).sort_values("store_id")
    cards = model.risk_cards(final, latest, V2_FEATURES)
    cards = context.add_external_comment(cards, weather)
    with open(out / "risk_cards.jsonl", "w", encoding="utf-8") as f:
        for c in cards:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"[cards] {len(cards)} store cards -> risk_cards.jsonl")

    # 3) anomaly cross-check
    checked = anomaly.cross_check(df, V1_FEATURES, contamination=0.15, z_threshold=3.0)
    counts = anomaly.case_counts(checked)
    label_share = (
        checked.groupby("anomaly_case")[LABEL]
        .apply(lambda s: s.value_counts(normalize=True).reindex([0, 1, 2], fill_value=0).round(3).tolist())
        .to_dict()
    )
    checked[checked["anomaly_case"] != "NORMAL"][
        ["store_id", "snapshot_date", "anomaly_case", "anomaly_score_if", "robust_z_max_abs", "robust_z_top_metric", LABEL]
    ].to_csv(out / "anomaly_cases.csv", index=False)
    print(f"[anomaly] {counts}")

    summary = {
        "data": {"rows": int(len(df)), "stores": int(df["store_id"].nunique()), "days": days, "seed": seed},
        "classification": [r.as_dict() for r in results],
        "anomaly_case_counts": counts,
        "anomaly_label_share_normal_watch_risk": label_share,
        "example_card": cards[0],
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stores", type=int, default=200)
    p.add_argument("--days", type=int, default=184)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("outputs"))
    a = p.parse_args()
    pd.set_option("display.width", 160)
    run(a.stores, a.days, a.seed, a.out)


if __name__ == "__main__":
    main()
