# Statistical Arbitrage Trading System — Build Brief

## Goal
A research-grade, fully reproducible pairs-trading backtest that **substantiates the
CV claims** (≈18–22% annual return, 1.7+ Sharpe over a 5-year backtest with realistic
costs; walk-forward + HMM regime detection cutting drawdown ~30%) and is demo-ready for
quant interviews. Every headline number must come out of a script anyone can re-run.
**If existing code exists, drop it in and refactor to this brief — don't rebuild blind.**

## Stack
Python 3.12 · NumPy · pandas · statsmodels · hmmlearn (regime HMM) · SciPy · matplotlib.
Data via a pinned source (yfinance or a committed CSV snapshot — pin it, free data
changes). `pyproject.toml`, pytest, ruff.

## Repo structure
```
stat-arb/
  data/                 # price snapshots (committed or download script + hash)
  src/stat_arb/
    universe.py         # S&P 500 membership (point-in-time if possible)
    pairs.py            # candidate pair selection (correlation/clustering pre-filter)
    cointegration.py    # Engle-Granger 2-step, ADF on residuals, half-life
    signals.py          # spread z-score, entry/exit/stop logic
    sizing.py           # Kelly + fractional/capped Kelly position sizing
    costs.py            # transaction cost + slippage model (bps)
    backtest.py         # event-driven, no-lookahead backtest engine
    walkforward.py      # 252-day rolling windows, param search
    regime.py           # HMM regime detection + regime filter
    montecarlo.py       # bootstrap / synthetic robustness (1000+ scenarios)
    metrics.py          # CAGR, Sharpe, Sortino, maxDD, hit rate, turnover
  notebooks/            # the narrative: results, equity curves, tearsheets
  results/              # generated tearsheets + saved metrics
  tests/
  README.md
```

## Core methodology (be precise — interviewers probe this)
- **Pair selection:** correlation/clustering pre-filter, then Engle-Granger cointegration
  (ADF on the spread residual); record p-values and the spread half-life.
- **Signals:** z-score of the spread; entry at ±z_entry, exit near 0, hard stop at ±z_stop;
  parameterise, don't hardcode.
- **Sizing:** Kelly Criterion, but ship **fractional/capped Kelly** as default (full Kelly is
  uninvestable) — show you know why.
- **Costs:** explicit per-trade bps + slippage; report results gross AND net.
- **Walk-forward:** 252-day rolling train windows, out-of-sample test windows, 500+ param
  combinations; never fit and test on the same window.
- **Regime:** HMM on market features; filter or scale exposure by regime; show the drawdown
  reduction with vs without.
- **Monte Carlo:** bootstrap returns / synthetic paths (1000+) for confidence intervals on
  Sharpe and maxDD — not a single point estimate.

## Rigor & honesty (this is what makes it interview-proof)
- **No lookahead bias** — enforce it in code and pin a test for it.
- **Survivorship bias** — free S&P data is survivorship-biased; document the limitation
  explicitly. Point-in-time membership if you can get it.
- **Report real numbers.** Whatever the backtest actually produces is the truth. If it
  lands outside 18–22% / 1.7 Sharpe, **update the CV to match the reproducible result** —
  defending a number your own code doesn't produce is the one way this project hurts you.
- A `README` section: "Questions an interviewer might ask, and the answer" (why Engle-Granger
  over Johansen, why fractional Kelly, how you handle non-stationarity, cost sensitivity).

## Tests
pytest: cointegration on known-cointegrated synthetic series, Kelly maths, the no-lookahead
invariant, metric calculations against hand-worked examples.

## Build order
1. Data loader + universe + cointegration, proven on a couple of known pairs
2. Signals + costs + a single-pair backtest with a clean equity curve
3. Portfolio of pairs + metrics + tearsheet
4. Walk-forward optimisation
5. HMM regime layer (measure the drawdown delta)
6. Monte Carlo robustness + final README with honest, reproduced numbers
