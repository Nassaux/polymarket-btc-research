# Decision log

A selection of decisions, with the evidence behind each. Parameter values are left out on purpose.

| # | Decision | Evidence / reasoning | Outcome |
|---|---|---|---|
| 1 | Set a minimum entry price | Trade-log analysis by entry price bucket | Kept: strongly supported by the data |
| 2 | Block re-entry in the same 15-minute window after a loss | Repeated losses clustered within single windows | Kept |
| 3 | Use spot rather than perpetual futures as the reference BTC price | Better alignment with how the markets settle | Kept |
| 4 | Treat gap losses as a structural issue, not bad luck | Loss attribution showed price gaps as the main P&L leak | Drove the work on stop placement |
| 5 | Run MAE/MFE analysis before changing signals | Needed to know whether entries, stops or exits were the problem | Stop geometry was the binding constraint |
| 6 | Widen the stop-loss | Staged backtest | Rejected: results unreliable across periods |
| 7 | "Probe then add" position sizing | Fee modelling on historical trades | Rejected: taker fees consume the remaining gross edge |
| 8 | Frequent (every few days) filter updates | Noise band at 30–55 trades per cell | Rejected: updates are batched |
| 9 | Monitor API rate-limit headers and alert on them | The exchange moved to stricter enforcement | Added, with Telegram alerts |
| 10 | Automate redeploys through CI | Weighed against keeping human judgment in the loop | Deferred: local log orchestrator plus review instead |
| 11 | Require a test-period confidence bound and a permutation baseline before accepting a filter cell | Shuffled-outcome runs passed nearly as many cells as real data under the old "positive in both periods" gate | Kept: gate tightened, baseline run on every scan |
