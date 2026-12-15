"""Stability matrix: find filter cells that hold up out of sample.

Method
------
1. Split the trade log chronologically into train and test (no shuffling: the
   test period always comes after the train period).
2. For a pair of features, cut each into quantile buckets using *train* edges only,
   so no information from the test period leaks into the bucketing.
3. For every cell (bucket_x, bucket_y) compute trade count and expectancy
   (mean return per trade) in train and in test.
4. A cell is "stable" only if it has at least `min_trades` in both periods, a
   positive expectancy in train, and a test expectancy whose *lower confidence
   bound* is above zero. "Positive in both periods" alone is not enough: under pure
   noise roughly a quarter of cells pass it by chance.
5. Compare the number of stable cells with a permutation null: shuffle the outcomes,
   rerun the scan many times and count how many cells pass on noise alone. The
   result is only interesting if the real count sits clearly above that range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class StabilityConfig:
    train_frac: float = 0.6
    n_buckets: int = 5
    min_trades: int = 30
    target: str = "pnl_pct"
    # One-sided z for the test-period lower bound (1.645 ~ 95% one-sided)
    z: float = 1.645


def chronological_split(df: pd.DataFrame, train_frac: float, time_col: str = "entry_time"):
    df = df.sort_values(time_col).reset_index(drop=True)
    cut = int(len(df) * train_frac)
    return df.iloc[:cut].copy(), df.iloc[cut:].copy()


def _train_edges(train: pd.Series, n_buckets: int) -> np.ndarray:
    edges = np.unique(np.quantile(train, np.linspace(0, 1, n_buckets + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def _cell_stats(df: pd.DataFrame, fx: str, fy: str, target: str) -> pd.DataFrame:
    g = df.groupby(["bx", "by"], observed=False)[target]
    return pd.DataFrame({"n": g.size(), "expectancy": g.mean(), "sd": g.std()})


def stability_matrix(df: pd.DataFrame, fx: str, fy: str, cfg: StabilityConfig | None = None) -> pd.DataFrame:
    """Return one row per cell with train/test counts, expectancy and a stable flag."""
    cfg = cfg or StabilityConfig()
    train, test = chronological_split(df, cfg.train_frac)

    ex, ey = _train_edges(train[fx], cfg.n_buckets), _train_edges(train[fy], cfg.n_buckets)
    for part in (train, test):
        part["bx"] = pd.cut(part[fx], ex, labels=False, include_lowest=True)
        part["by"] = pd.cut(part[fy], ey, labels=False, include_lowest=True)

    tr = _cell_stats(train, fx, fy, cfg.target).add_suffix("_train")
    te = _cell_stats(test, fx, fy, cfg.target).add_suffix("_test")
    cells = tr.join(te, how="outer").reset_index()
    cells[["n_train", "n_test"]] = cells[["n_train", "n_test"]].fillna(0).astype(int)

    se_test = cells["sd_test"] / np.sqrt(cells["n_test"].clip(lower=1))
    cells["test_lower_bound"] = cells["expectancy_test"] - cfg.z * se_test
    cells = cells.drop(columns=["sd_train", "sd_test"])

    enough = (cells["n_train"] >= cfg.min_trades) & (cells["n_test"] >= cfg.min_trades)
    cells["naive_pass"] = enough & (cells["expectancy_train"] > 0) & (cells["expectancy_test"] > 0)
    cells["stable"] = cells["naive_pass"] & (cells["test_lower_bound"] > 0)
    cells["feature_x"], cells["feature_y"] = fx, fy
    return cells


def scan_pairs(df: pd.DataFrame, features: list[str], cfg: StabilityConfig | None = None) -> pd.DataFrame:
    """Run the matrix over every feature pair and stack the results."""
    cfg = cfg or StabilityConfig()
    out = [
        stability_matrix(df, fx, fy, cfg)
        for i, fx in enumerate(features)
        for fy in features[i + 1 :]
    ]
    return pd.concat(out, ignore_index=True)


def permutation_null(
    df: pd.DataFrame, features: list[str], cfg: StabilityConfig | None = None, n_perm: int = 200, seed: int = 0
) -> pd.DataFrame:
    """Shuffle the outcome column `n_perm` times and count passing cells on pure noise.

    Shuffling keeps timestamps, features and the overall return distribution, but
    breaks any link between features and outcome. Returns one row per permutation
    with the number of cells passing the naive gate and the strict gate.
    """
    cfg = cfg or StabilityConfig()
    rng = np.random.default_rng(seed)
    rows = []
    shuffled = df.copy()
    for _ in range(n_perm):
        shuffled[cfg.target] = rng.permutation(df[cfg.target].to_numpy())
        cells = scan_pairs(shuffled, features, cfg)
        rows.append({"naive_pass": int(cells["naive_pass"].sum()), "stable": int(cells["stable"].sum())})
    return pd.DataFrame(rows)
