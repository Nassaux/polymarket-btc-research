"""Synthetic trade generator.

Produces a trade log with the same *shape* as the live system's log so the research
tools can be demonstrated end to end. No live data, thresholds or signals are used:
the small edge planted here is arbitrary and exists only so the demo has something
to find.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSIONS = ["asia", "europe", "us"]


def generate_trades(n: int = 6000, seed: int = 7) -> pd.DataFrame:
    """Return a synthetic trade log, one row per trade, ordered in time."""
    rng = np.random.default_rng(seed)

    ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.sort(rng.uniform(0, 300, n)), unit="D")
    hour = ts.hour
    session = np.where(hour < 8, "asia", np.where(hour < 15, "europe", "us"))

    df = pd.DataFrame(
        {
            "trade_id": np.arange(n),
            "entry_time": ts,
            "session": session,
            # Window position: seconds elapsed in the 15-minute market window
            "seconds_into_window": rng.integers(0, 900, n),
            # Entry price of the binary share (implied probability)
            "entry_price": rng.uniform(0.55, 0.95, n).round(3),
            # Multi-horizon BTC spot returns before entry, in %
            "btc_ret_60s": rng.normal(0, 0.08, n),
            "btc_ret_300s": rng.normal(0, 0.18, n),
            # Realised volatility over the prior 15 minutes, annualised-ish units
            "realized_vol": rng.lognormal(mean=-0.2, sigma=0.35, size=n),
            "rsi_14": np.clip(rng.normal(50, 12, n), 5, 95),
        }
    )

    # Arbitrary planted edge: momentum in the direction of the trade, in calmer markets
    edge = 0.04 * np.tanh(df["btc_ret_300s"] / 0.15) - 0.03 * (df["realized_vol"] - 0.85)
    p_win = np.clip(df["entry_price"] + edge, 0.01, 0.99)
    win = rng.uniform(size=n) < p_win

    # Return per unit staked on a binary share bought at entry_price
    payoff_win = (1 - df["entry_price"]) / df["entry_price"]
    df["win"] = win
    df["pnl_pct"] = np.where(win, payoff_win, -1.0) * 100

    # Max adverse / favourable excursion of the share price during the trade, in %
    path_noise = rng.gamma(2.0, 4.0, n)
    df["mae_pct"] = -np.where(win, path_noise * 0.6, path_noise * 1.8 + 10)
    df["mfe_pct"] = np.where(win, payoff_win * 100 + rng.gamma(1.5, 1.0, n), rng.gamma(1.2, 3.0, n))
    return df
