import json

from frima_ml import context, model, synthetic
from frima_ml.features import LABEL, V2_FEATURES
from frima_ml.pipeline import run


def test_synthetic_schema_and_labels():
    df = synthetic.generate_snapshots(n_stores=5, days=40, seed=1)
    assert len(df) == 5 * 40
    assert set(V2_FEATURES) <= set(df.columns)
    assert set(df[LABEL].unique()) <= {0, 1, 2}
    assert df[V2_FEATURES].isna().sum().sum() == 0


def test_store_split_has_no_shared_store():
    df = synthetic.generate_snapshots(n_stores=20, days=30, seed=2)
    tr, va = model.split(df, how="store")
    assert set(df.iloc[tr]["store_id"]).isdisjoint(df.iloc[va]["store_id"])


def test_external_comment_rules():
    assert "특이한" in context.external_comment(0, 1, 100, 10)
    assert "강수량" in context.external_comment(2, 0, 45, 0)
    assert "+6.0" in context.external_comment(1, 0, 0, 6.0)
    assert "내부 요인" in context.external_comment(2, 0, 0, 0)


def test_pipeline_end_to_end(tmp_path):
    summary = run(n_stores=30, days=60, seed=3, out=tmp_path)
    assert (tmp_path / "risk_cards.jsonl").exists()
    card = json.loads((tmp_path / "risk_cards.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert 1 <= len(card["top_factors"]) <= 3
    assert all(f["shap_value"] > 0 for f in card["top_factors"])
    assert "external_factor_comment" in card
    assert sum(summary["anomaly_case_counts"].values()) == 30 * 60
