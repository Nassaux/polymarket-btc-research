# Polymarket BTC 15-Minute Markets: Research & Trading System

An always-on automated system that trades Polymarket's 15-minute "Will BTC be up or down?" binary markets, and the research framework used to decide what it is allowed to trade.

> **What's in this repo:** the architecture, the research methodology, the decision log, and a runnable version of the research tools **on synthetic data**. **What's not:** the live code, signal definitions, thresholds, filters, wallet details and real P&L. Those stay private for obvious reasons.

## At a glance

- **Two services, always on in the cloud:** a data and signal service, and a separate execution service, with logging and Telegram alerting
- **Data:** five market and platform APIs across two venues (prediction-market order book + exchange spot price)
- **Research loop:** 17,000+ recorded trades and 20+ candidate variables. Every candidate filter is validated on unseen data, and the large majority are rejected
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

A filter only reaches production if it survives out of sample.

1. **Chronological split.** Train on earlier trades, test on later ones. No shuffling, so the test period is always "the future".
2. **Bucket on train only.** Feature quantile edges come from the train period, so the test period never leaks into the bucketing.
3. **Stability matrix.** For every pair of features, compute trade count and expectancy per cell in train and in test.
4. **Gates.** A cell counts as stable only with enough trades in *both* periods and positive expectancy in *both*. A great train number on its own counts for nothing.
5. **Excursion analysis (MAE/MFE).** Check whether losses come from the entry signal, the stop placement or the exit.

| Stability matrix (one feature pair) | Train vs test across all pairs |
|---|---|
| ![Heatmap](outputs/stability_heatmap.png) | ![Scatter](outputs/stability_scatter.png) |

The scatter is the key view: cells with strong train results scatter all over the place in test. That's why most candidates get rejected, and why filters aren't updated more often than the sample size can support.

![MAE vs MFE](outputs/mae_mfe.png)

Full write-up: [`docs/research-method.md`](docs/research-method.md)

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
python run_demo.py        # writes charts and stability_cells.csv to outputs/
python -m pytest -q       # tests for the split, gates and stable-cell rule
```

The synthetic generator ([`src/research/synthetic.py`](src/research/synthetic.py)) produces a trade log with the same shape as the live one and uses only generic, well-known features: multi-horizon BTC returns, realised volatility, RSI, position in the 15-minute window, session and entry price. Its small planted edge is arbitrary and exists only so the tools have something to find.

## Repository layout

```text
├── run_demo.py                  # end-to-end demo on synthetic data
├── config.example.yaml          # config shape; real values are private
├── src/research/
│   ├── synthetic.py             # synthetic trade log
│   ├── stability_matrix.py      # chronological split, buckets, gates
│   └── excursions.py            # MAE / MFE summaries
├── tests/                       # pytest
├── docs/                        # architecture, method, decision log
└── outputs/                     # generated charts
```
