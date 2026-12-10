"""MAE / MFE analysis.

Maximum adverse excursion (MAE) is how far a trade went against you before it closed;
maximum favourable excursion (MFE) is how far it went in your favour. Plotting the two
for winners and losers answers questions that P&L alone cannot:

- Do losers show a clear MAE level that winners rarely reach? Then the stop-loss
  placement matters more than the entry signal.
- Do winners give back a lot of MFE? Then the exit, not the entry, is the leak.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def excursion_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Median and 90th-percentile excursions for winners vs losers."""
    rows = []
    for label, part in (("winners", df[df["win"]]), ("losers", df[~df["win"]])):
        rows.append(
            {
                "group": label,
                "trades": len(part),
                "median_mae_pct": part["mae_pct"].median(),
                "worst_decile_mae_pct": part["mae_pct"].quantile(0.10),
                "median_mfe_pct": part["mfe_pct"].median(),
            }
        )
    return pd.DataFrame(rows)


def winners_hitting_stop(df: pd.DataFrame, stop_pct: float) -> float:
    """Share of winning trades whose MAE would have touched a stop at `stop_pct` (negative)."""
    winners = df[df["win"]]
    return float(np.mean(winners["mae_pct"] <= stop_pct)) if len(winners) else float("nan")
