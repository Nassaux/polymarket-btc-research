# Research method

## Problem

Markets settle every 15 minutes, so trade counts grow quickly. But once you slice the data by two or three conditions, each slice holds only a few dozen trades. With that many slices, some will look excellent by pure chance. The research process exists to tell real effects from noise before any money depends on them.

## How the work evolved

1. Paper trading from raw session logs
2. Structured trade logs in Excel, with manual analysis
3. Automated Python pipelines over the full trade history, and dashboards for monitoring

## Stability matrix

Implemented in [`src/research/stability_matrix.py`](../src/research/stability_matrix.py).

- **Chronological split:** train on the earlier part of the history, test on the later part.
- **Train-only bucket edges:** quantile edges come from the train period, so the test period is binned exactly as live data would be.
- **Per-cell statistics:** trade count and expectancy (mean return per trade), separately for train and test.
- **Gates:** minimum trade count in both periods, positive expectancy in train, and a test-period expectancy whose one-sided 95% lower confidence bound is above zero.
- **Reading the output:** the train vs test scatter shows how weakly train performance predicts test performance. Cells that pass the gates are candidates, not conclusions. They then go through a staged backtest and a review before going live.

## Permutation baseline

Implemented as `permutation_null` in the same module.

The first version of the gate only required positive expectancy in both periods. Under pure noise about half of cells are positive in each period, so roughly a quarter pass both by chance, and more when the average trade is slightly positive. With hundreds of cells tested, that gate accepted almost as many cells on shuffled data as on real data.

The baseline makes this measurable: shuffle the outcome column (keeping timestamps, features and the return distribution), rerun the full scan, and repeat 200 times. That gives the number of passing cells to expect from luck alone. Two things come out of it:

- **Is there anything here at all?** The real count must sit clearly above the shuffled range.
- **How much of it is luck?** The average shuffled count divided by the real count estimates the share of passing cells that are false positives. That's why passing cells still go through a staged backtest.

A confidence bound per cell doesn't solve multiple testing on its own (with 375 cells, a 95% bound still lets noise through); the baseline is what puts a number on it.

## Excursion analysis (MAE / MFE)

Implemented in [`src/research/excursions.py`](../src/research/excursions.py).

For each trade, record how far it went against the position (MAE) and in its favour (MFE). Comparing winners and losers shows where losses come from:

- Losers with deep MAE that winners rarely reach → the issue is stop placement
- Winners with high MFE that gave a lot back → the issue is the exit
- Neither pattern → the issue is the entry signal

On the live system, this analysis showed that stop placement was the binding constraint.

## Sample size and update cadence

Binary payoffs are very noisy: at a 0.75 entry, one loss wipes out three wins.

At 30–55 trades per cell, the confidence interval on expectancy is wide. Changing filters every few days would mostly chase noise, so updates are batched and only made once enough new trades have built up.

## What is not published

The actual feature list beyond generic ones, bucket edges, filter combinations, entry and exit parameters, sizing, and live performance.
