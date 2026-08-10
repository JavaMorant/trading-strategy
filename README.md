# Statistical Arbitrage: Signal to Execution

A research-grade, fully reproducible market-neutral **pairs-trading** backtest on a fixed
universe of 57 liquid US large-caps — Engle-Granger cointegration, walk-forward parameter
selection, fractional-Kelly sizing, realistic costs, and a **deflated Sharpe ratio** so the
headline number accounts for how many strategies were tried.

Every figure on the accompanying CV is produced by a script in this repo. If the reproduced
number differs from a claim, **the claim changes, not the code.**

> **Status: rebuild in progress.** See `PROGRESS.md` for the phase log and definition of done.

**Scope is deliberately narrow, and the docs say so rather than implying more.** No HMM regime
layer, no 500-combination sweep, no point-in-time index membership — see *Scope* below. Nothing
in this repo describes a capability it does not have.

## Reproduce

```bash
uv sync                          # Python 3.12 env, pinned deps
uv run python -m stat_arb.data   # fetch + pin the price snapshot -> data/prices.parquet + manifest.json
uv run pytest                    # 108 honesty invariants; hermetic, no network
uv run pytest -m network         # opt-in: the one test that downloads
# (tearsheet entry point over the real evaluated window lands with Phase 3)
```

`data/manifest.json` is committed and records the tickers, date range, row count and SHA256 of
the snapshot every reported number came from. The parquet itself is gitignored and refetched —
and because the source retroactively revises adjusted closes on every dividend, a refetch
**will not** reproduce the old bytes. That is what the hash is for: `load_prices` refuses to
serve a cache whose SHA no longer matches the manifest rather than quietly using different data.

## Scope (what is in, and what was cut on purpose)

| | |
|---|---|
| **In** | Fixed 57-name universe · Engle-Granger pair selection · z-score signal · fractional-Kelly sizing · explicit costs · walk-forward · deflated Sharpe |
| **Cut** | HMM regime layer · 500+ combination sweep · point-in-time S&P 500 membership · live/paper execution engine |

The cuts are labelled simplifications, decided up front, not things that quietly failed. The CV
bullet is written to match what is here — the deflated Sharpe is worth more than a regime layer
nobody can defend line by line.

## Method (one line each)

- **Universe** — a fixed, sector-tagged list of 57 large-caps continuously listed 2019–2026.
  **Survivorship-biased by construction**, in the optimistic direction; see `universe.py`.
- **Pair selection** — within-sector candidates only (economic prior first, so a 5% test means
  something), then Engle-Granger cointegration (ADF on the residual spread, proper MacKinnon
  critical values); record p-value, direction and half-life.
- **Signal** — z-score of the spread; enter at ±z, exit near 0, hard stop beyond.
- **Sizing** — fractional/capped Kelly (full Kelly is uninvestable).
- **Costs** — explicit commission (bps) + slippage; results reported gross **and** net.
- **Validation** — 252-day walk-forward, out-of-sample only, over a small honest grid
  (~30–50 combinations); deflated Sharpe computed on that real, clustered trial count.
- **Robustness** — bootstrap / synthetic Monte Carlo for confidence intervals, not point estimates.

## Questions an interviewer might ask, and where the answer lives

*(Filled as each phase lands — this section is the point of the project.)*

| Question | Answer |
|---|---|
| "Cointegration vs correlation?" | We test the *spread* for a unit root, not price correlation — and on real data KO/PEP is 0.7-correlated in returns and **not** cointegrated. Pinned in `test_pipeline_e2e.py`. |
| "In-sample or out-of-sample Sharpe?" | Out. Walk-forward, tested on windows after training. *(Phase 4)* |
| "How many parameters did you try?" | The trial count — and it's exactly why the Sharpe is deflated. *(Phase 6)* |
| "Half-life / holding period?" | Reported per pair from the OU fit — e.g. XOM/CVX reverts in ~12 trading days over 2019–21. See `half_life()`. |
| "Survivorship bias?" | **Documented, not fixed.** Fixed universe of names that survived to 2026 → the backtest is optimistic. Direction stated, free fix named (`fja05680/sp500`), not applied. See `universe.py`. |
| "How is this reproducible if the data changes?" | It isn't unless you pin it. `data/manifest.json` holds the SHA256 of the exact snapshot; `load_prices` refuses a cache that no longer matches. |
| "What costs did you assume?" | 0.5 bp commission + 2.0 bp half-spread **per side, per leg** → **10 bps per completed pair round trip**. Deliberately ~2-4x the quoted mega-cap spread, to stand in for the impact term we don't model. Excluded *by name*: market impact, short borrow (~25-50 bp/yr), leg-drift rebalancing (~25 bp/yr). See `costs.py`. |
| "Where's the lookahead in the hedge ratio?" | There isn't one: β, α and σ are fitted on the window **ending at t-1** and applied to the price at t, so the residual is out-of-sample. Pinned against an explicit per-bar OLS loop, and by mutating prices after bar k and proving nothing before it moves. |
| "When do you actually trade the signal?" | Next bar. z is computed at the close of t, the position is held over t+1. `lag=0` turns +6.9% into **-4.3%** on the fixture — and note the direction: a *contrarian* signal back-tests **worse** with same-bar execution, so plausible-looking numbers are no evidence the lag is right. |
| "Is it really dollar-neutral?" | It is **hedge-ratio neutral** — legs sized (1, −β), which equals equal-dollar only when β = 1. On real XOM/CVX the residual net dollar exposure reaches ~0.6 of gross. Stated, not claimed away. |
| "Why fractional Kelly?" | f\* = μ/σ² is linear in μ, the hardest quantity in finance to estimate: 20,000 daily observations still mis-estimate f\* by >15% (pinned test). Half Kelly keeps **75% of the growth for half the volatility**; double Kelly gives **zero** growth. At full Kelly your vol equals your Sharpe. |
| "Is that Sharpe on excess returns?" | Yes, by construction — a self-financing long-short book's P&L is *already* an excess return over cash, so subtracting T-bills would double-count. That differs from a long-only backtest over a 5%-cash-rate window. |

## Honesty constraints (non-negotiable)

- No lookahead — the hedge ratio for a decision is fit only on data up to that decision;
  pinned as a test.
- Real costs — no "net of costs" without a number behind it.
- Deflated Sharpe uses an **effective (clustered)** trial count, not the raw N of a correlated grid.
- Sharpe on **excess** returns over T-bills (cash rates are not negligible over the window).
