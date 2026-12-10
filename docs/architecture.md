# Architecture

## Services

| Component | Runs on | Responsibility |
|---|---|---|
| Signal service | Cloud (Railway), 24/7 | Pulls market and price data, computes features, checks the active filters, emits signals, logs every evaluation |
| Execution service | Cloud (Railway), 24/7 | Receives signals, runs pre-trade risk checks, places and manages orders, logs fills and exits |
| Monitoring | Cloud | Telegram alerts on errors, stalls and anomalies; watches API rate-limit response headers |
| Research pipeline | Local | Cleans and reconciles logs, runs the stability matrix and excursion analysis, proposes filter updates |

Splitting signal generation from execution means each can be restarted, redeployed or paused on its own, and every signal can be audited against what was actually executed.

## Data flow

1. **Ingest:** prediction-market order book and market metadata, plus BTC spot price from an exchange.
2. **Features:** price changes over several horizons, volatility, momentum-style indicators, session and position in the 15-minute window.
3. **Signal:** the features are checked against the currently approved filters.
4. **Execution:** risk checks, then the order. Fills, exits and fees are logged.
5. **Logging:** every evaluation, signal, order and error is written with timestamps, so any trade can be traced back to the inputs that produced it.

## Operations

- **Daily routine:** reconcile live trades against the logs, check data quality (gaps, stale feeds, duplicate events) and review KPI dashboards.
- **Alerting:** Telegram notifications for service errors, missing heartbeats and rate-limit warnings.
- **Rate limits:** the exchange API's rate-limit headers are logged and alerted on before enforcement becomes a problem.
- **Deployments:** Git-versioned, redeployed via CLI after a human reviews the change. There's no automatic deploy from research output.
- **Secrets:** API keys and signing credentials live in environment variables on the host, never in the repository.
