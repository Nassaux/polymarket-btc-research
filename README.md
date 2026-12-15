# Signal or noise? Validating trading filters on Polymarket's 15-minute BTC markets

I run an always-on automated system that trades Polymarket's 15-minute "Will BTC be up or down?" binary markets. The hard part isn't the bot. It's deciding which filters deserve real money: once you slice thousands of trades by a few conditions, some slices look excellent by pure luck. This repo shows the research framework I use to tell the two apart, and the decisions it led to.

**The short version:** my first validation gate ("positive in train *and* in test") passed almost as many cells on shuffled, meaningless data as on the real data. I added a confidence bound and a permutation baseline. Now the passing cells sit far outside the noise range, and I know roughly how many of them are still likely to be luck.

> **What's in this repo:** the architecture, the research methodology, the decision log, and a runnable version of the research tools **on synthetic data**. **What's not:** the live code, signal definitions, thresholds, filters, wallet details and real P&L. Those stay private for obvious reasons.

## At a glance

- **Two services, always on in the cloud:** a data and signal service, and a separate execution service, with logging and Telegram alerting
- **Data:** five market and platform APIs across two venues (prediction-market order book + exchange spot price)
- **Research loop:** 17,000+ recorded trades and 20+ candidate variables. Every candidate filter is validated on unseen data and checked against a noise baseline; the large majority are rejected
- **Daily operations:** reconcile live output with the logs, flag anomalies and data-quality faults, track KPIs on dashboards
- **Stack:** Python (pandas, NumPy), REST/WebSocket APIs, Railway, Git, Telegram Bot API, Power BI

## Architecture

```mermaid
flowchart LR
    subgraph Sources
        A[Prediction market<br/>order book & markets]
        B[Exchange BTC<br/>spot feed]
    end
    subgraph Cloud["Cloud (always on)"]
        C[Signal service<br/>features + filter checks]
        D[Execution service<br/>orders + risk checks]
        E[(Trade & event logs)]
        F[Monitoring<br/>alerts, rate-limit watch]
    end
    subgraph Local["Local research"]
        G[Cleaning &<br/>reconciliation]
        H[Stability matrix<br/>+ MAE/MFE]
        I{Human review}
    end
    A --> C
    B --> C
    C -->|signal| D
    D -->|orders| A
    C --> E
    D --> E
    E --> F
    E --> G --> H --> I
    I -->|approved filter update| C
```

More detail: [`docs/architecture.md`](docs/architecture.md)

## Research method

A filter only reaches production if it survives out of sample **and** beats what noise alone would produce.

1. **Chronological split.** Train on earlier trades, test on later ones. No shuffling, so the test period is always "the future".
2. **Bucket on train only.** Feature quantile edges come from the train period, so the test period never leaks into the bucketing.
3. **Stability matrix.** For every pair of features, compute trade count and expectancy per cell in train and in test.
4. **Gates.** A cell counts as stable only with enough trades in both periods, positive expectancy in train, and a test expectancy whose **lower 95% confidence bound** is above zero.
5. **Permutation baseline.** Shuffle the outcomes 200 times, rerun the whole scan, and count how many cells pass on noise. The real count has to sit clearly outside that range.
6. **Excursion analysis (MAE/MFE).** Check whether losses come from the entry signal, the stop placement or the exit.

### Why the confidence bound and the baseline matter

![Permutation null](outputs/permutation_null.png)

With 375 cells tested, "positive in both periods" is a weak bar: about a quarter of cells clear it by chance. On the left, the old gate passes 120 real cells against ~104 on shuffled data, so most of what it finds is noise. On the right, the stricter gate passes 43 real cells against ~13 on noise. That's a real signal, and it also says that roughly a third of the passing cells are still expected to be luck. **Passing cells are candidates, not conclusions:** they still go through a staged backtest and a review before going live.

| Stability matrix (one feature pair) | Train vs test across all pairs |
|---|---|
| ![Heatmap](outputs/stability_heatmap.png) | ![Scatter](outputs/stability_scatter.png) |

The scatter shows how weakly train results predict test results. The orange cells are positive in both periods but within the noise band: the old gate would have accepted them.

![MAE vs MFE](outputs/mae_mfe.png)

Full write-up: [`docs/research-method.md`](docs/research-method.md)

### Why this matters beyond trading

It's the same problem as judging an A/B test, a campaign or a lead-scoring rule: slice the data enough ways and something always looks like a winner. Splitting by time, setting a baseline for "what luck looks like" and keeping a decision log are how I'd approach any of those.

## Decisions log (selection)

Highlights of what was tested, kept and rejected (full list in [`docs/decision-log.md`](docs/decision-log.md)):

- **Stop-loss placement, not signal quality, was the binding constraint.** MAE/MFE analysis showed that, and simply widening the stop proved unreliable in staged backtests.
- **Rejected adding to a position after an initial "probe" entry:** taker fees eat whatever edge is left.
- **Filters aren't updated more often than the data supports:** at 30–55 trades per cell the noise band is too wide for frequent changes.
- **Redeploys stay human-in-the-loop:** a local log orchestrator with review beats fully automated CI deploys at this stage.

## Run the demo

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_demo.py        # writes charts and stability_cells.csv to outputs/ (~30 s, 200 shuffles)
python -m pytest -q       # tests for the split, gates, confidence bound and permutation null
```

The synthetic generator ([`src/research/synthetic.py`](src/research/synthetic.py)) produces a trade log with the same shape as the live one and uses only generic, well-known features: multi-horizon BTC returns, realised volatility, RSI, position in the 15-minute window, session and entry price. Its small planted edge is arbitrary and exists only so the tools have something to find.

## Repository layout

```text
├── run_demo.py                  # end-to-end demo on synthetic data
├── config.example.yaml          # config shape; real values are private
├── src/research/
│   ├── synthetic.py             # synthetic trade log
│   ├── stability_matrix.py      # chronological split, buckets, gates, permutation null
│   └── excursions.py            # MAE / MFE summaries
├── tests/                       # pytest
├── docs/                        # architecture, method, decision log
└── outputs/                     # generated charts
```
