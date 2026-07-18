# Statistical Arbitrage: Signal to Execution

A research-grade, fully reproducible market-neutral **pairs-trading** backtest on S&P 500
equities — Engle-Granger cointegration, walk-forward parameter selection, an HMM regime
filter, fractional-Kelly sizing, realistic costs, and a **deflated Sharpe ratio** so the
headline number accounts for how many strategies were tried.

Every figure on the accompanying CV is produced by a script in this repo. If the reproduced
number differs from a claim, **the claim changes, not the code.**

> **Status: rebuild in progress.** See `PROGRESS.md` for the phase log and definition of done.

## Reproduce

```bash
uv sync                      # Python 3.12 env, pinned deps
uv run pytest                # the honesty invariants (no-lookahead, cointegration, Kelly, metrics)
# (full backtest entry point lands with Phase 3)
```

## Method (one line each)

- **Pair selection** — correlation/clustering pre-filter, then Engle-Granger cointegration
  (ADF on the residual spread, proper MacKinnon critical values); record p-value and half-life.
- **Signal** — z-score of the spread; enter at ±z, exit near 0, hard stop beyond.
- **Sizing** — fractional/capped Kelly (full Kelly is uninvestable).
- **Costs** — explicit commission (bps) + slippage; results reported gross **and** net.
- **Validation** — 252-day walk-forward; out-of-sample only; deflated Sharpe on the trial count.
- **Regime** — HMM on market features; scale/filter exposure by regime; report the drawdown delta.
- **Robustness** — bootstrap / synthetic Monte Carlo for confidence intervals, not point estimates.

## Questions an interviewer might ask, and where the answer lives

*(Filled as each phase lands — this section is the point of the project.)*

| Question | Answer |
|---|---|
| "Cointegration vs correlation?" | We test the *spread* for a unit root, not price correlation — see `cointegration.py` docstring. |
| "In-sample or out-of-sample Sharpe?" | Out. Walk-forward, tested on windows after training. *(Phase 4)* |
| "How many parameters did you try?" | The trial count — and it's exactly why the Sharpe is deflated. *(Phase 6)* |
| "Half-life / holding period?" | Reported per pair from the OU fit — see `half_life()`. |
| "Survivorship bias?" | Point-in-time S&P 500 membership where available; documented otherwise. *(Phase 1)* |
| "What costs did you assume?" | Commission + slippage in bps — see `costs.py`. *(Phase 2)* |

## Honesty constraints (non-negotiable)

- No lookahead — the hedge ratio for a decision is fit only on data up to that decision;
  pinned as a test.
- Real costs — no "net of costs" without a number behind it.
- Deflated Sharpe uses an **effective (clustered)** trial count, not the raw N of a correlated grid.
- Sharpe on **excess** returns over T-bills (cash rates are not negligible over the window).
