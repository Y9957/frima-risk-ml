import numpy as np
import pandas as pd

from frima_ml import anomaly


def test_robust_z_flat_series_is_zero():
    s = pd.Series([5.0] * 10)
    assert (anomaly.robust_z(s) == 0).all()


def test_robust_z_flags_spike():
    s = pd.Series([10, 11, 9, 10, 10, 11, 9, 10, 50], dtype=float)
    z = anomaly.robust_z(s)
    assert z.iloc[-1] > 3
    assert z.iloc[:-1].abs().max() < 1.5


def test_robust_z_is_per_store():
    df = pd.DataFrame({
        "store_id": [1] * 5 + [2] * 5,
        "x": [100, 101, 99, 100, 100, 10, 11, 9, 10, 10],
    })
    out = anomaly.add_robust_z(df, metrics=["x"])
    # store 2's small values are normal for store 2
    assert out["rz_x"].abs().max() < 1.5


def test_classify_cases():
    cases = anomaly.classify_cases(np.array([1, 1, 0, 0]), np.array([4.0, 1.0, 3.5, 0.5]), z_threshold=3.0)
    assert list(cases) == ["BOTH", "IF_ONLY", "Z_ONLY", "NORMAL"]


def test_isolation_forest_flag_share():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("abcd"))
    score, flag = anomaly.isolation_forest_scores(X, contamination=0.1)
    assert len(score) == 500
    assert abs(flag.mean() - 0.1) < 0.02
