import numpy as np
import pandas as pd

from src.research.stability_matrix import (
    StabilityConfig,
    chronological_split,
    permutation_null,
    stability_matrix,
)
from src.research.synthetic import generate_trades


def test_split_is_chronological():
    df = generate_trades(n=500)
    train, test = chronological_split(df.sample(frac=1, random_state=0), 0.6)
    assert train["entry_time"].max() <= test["entry_time"].min()


def test_min_trade_gate_rejects_thin_cells():
    df = generate_trades(n=400)
    cells = stability_matrix(df, "btc_ret_300s", "realized_vol", StabilityConfig(min_trades=10_000))
    assert not cells["stable"].any()


def test_stable_requires_positive_in_both_periods():
    n = 1000
    df = pd.DataFrame(
        {
            "entry_time": pd.date_range("2026-01-01", periods=n, freq="h"),
            "a": np.tile([0.0, 1.0], n // 2),
            "b": np.tile([0.0, 0.0, 1.0, 1.0], n // 4),
        }
    )
    # Positive only where a == 1, everywhere in time
    df["pnl_pct"] = np.where(df["a"] == 1, 5.0, -5.0)
    cells = stability_matrix(df, "a", "b", StabilityConfig(n_buckets=2, min_trades=10))
    stable = cells[cells["stable"]]
    assert len(stable) > 0
    assert (stable["expectancy_train"] > 0).all() and (stable["expectancy_test"] > 0).all()


def test_lower_bound_gate_rejects_noisy_positive_cells():
    rng = np.random.default_rng(1)
    n = 400
    df = pd.DataFrame({"entry_time": pd.date_range("2026-01-01", periods=n, freq="h"),
                       "a": np.zeros(n), "b": np.zeros(n)})
    # Tiny positive mean buried in large noise: positive in both periods, not significant
    df["pnl_pct"] = 0.5 + rng.normal(0, 60, n)
    df.loc[df.index < 240, "pnl_pct"] += 1.0 - df.loc[df.index < 240, "pnl_pct"].mean()
    df.loc[df.index >= 240, "pnl_pct"] += 1.0 - df.loc[df.index >= 240, "pnl_pct"].mean()
    cells = stability_matrix(df, "a", "b", StabilityConfig(n_buckets=1, min_trades=10))
    assert cells["naive_pass"].all()
    assert not cells["stable"].any()


def test_permutation_null_shape():
    df = generate_trades(n=600)
    null = permutation_null(df, ["btc_ret_300s", "realized_vol", "rsi_14"], StabilityConfig(), n_perm=5)
    assert len(null) == 5
    assert set(null.columns) == {"naive_pass", "stable"}
