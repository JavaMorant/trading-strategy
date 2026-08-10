# Statistical Arbitrage: Signal to Execution

A research-grade, fully reproducible market-neutral **pairs-trading** backtest on a fixed
universe of 57 liquid US large-caps — Engle-Granger cointegration, walk-forward parameter
selection, fractional-Kelly sizing, realistic costs, and a **deflated Sharpe ratio** so the
headline number accounts for how many strategies were tried.

Every figure on the accompanying CV is produced by a script in this repo. If the reproduced
number differs from a claim, **the claim changes, not the code.**

**Scope is deliberately narrow, and the docs say so rather than implying more.** No HMM regime
layer, no 500-combination sweep, no point-in-time index membership — see *Scope* below. Nothing
in this repo describes a capability it does not have.

## The result, in one paragraph

Over a 2021–2026 walk-forward on 57 US large-caps, net of costs, the strategy's **out-of-sample
Sharpe is 0.42 ± 0.82 (t = 0.51)** on a 378-bar holdout the parameters never saw. The best of 36
parameter combinations scored 0.61 on dev — **below the 1.22 you would expect from the best of 36
strategies with no edge at all**, so its **deflated Sharpe is 0.12** and it does not survive.

**The honest conclusion is that this strategy has no demonstrated edge.** That is the finding,
not a failed build: the machinery that produced it — no-lookahead hedge ratios, a single-look
holdout, real costs, and a deflated Sharpe on the real trial count — is what the project is for.
A pairs book on mega-caps having been arbitraged away by 2021 is the expected answer; being able
to *show* it rather than quote a data-mined 2.4 is the point.

![Equity curve and drawdown](results/equity_curve.png)

Full tables, the whole 36-row grid, and every caveat: **[`results/metrics.md`](results/metrics.md)**.

## Reproduce

```bash
uv sync                          # Python 3.12 env, pinned deps
uv run python -m stat_arb.data   # fetch + pin the price snapshot -> data/prices.parquet + manifest.json
uv run pytest                    # 156 honesty invariants; hermetic, no network
uv run pytest -m network         # opt-in: the one test that downloads
uv run python -m stat_arb.run    # THE ENTRY POINT: dev/holdout walk-forward -> results/ (~80s)
```

`stat_arb.run` regenerates `results/metrics.md` and `results/equity_curve.png` from the cached
snapshot. Nothing in it is random, so two runs on the same snapshot produce identical files.

`data/manifest.json` is committed and records the tickers, date range, row count and SHA256 of
the snapshot every reported number came from. The parquet itself is gitignored and refetched —
and because the source retroactively revises adjusted closes on every dividend, a refetch
**will not** reproduce the old bytes. That is what the hash is for: `load_prices` refuses to
serve a cache whose SHA no longer matches the manifest rather than quietly using different data.

## Scope (what is in, and what was cut on purpose)

| | |
|---|---|
| **In** | Fixed 57-name universe · Engle-Granger pair selection · z-score signal · fractional-Kelly sizing · explicit costs · walk-forward · deflated Sharpe |
| **Cut** | HMM regime layer · 500+ combination sweep · point-in-time S&P 500 membership · live/paper execution engine · bootstrap/Monte-Carlo confidence intervals (the Lo standard error and the deflated Sharpe carry the uncertainty instead) |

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
- **Validation** — walk-forward in 63-bar blocks with pairs re-selected every block, split
  dev (70%) / holdout (30%); 36 combinations tried on dev, the winner run **once** on holdout;
  deflated Sharpe computed on that real trial count, raw and clustered.

## The numbers

| | Dev (best of 36) | **Holdout (frozen, run once)** |
|---|---:|---:|
| Window | 2021-07-01 → 2025-01-02 (882 bars) | **2025-01-03 → 2026-07-09 (378 bars)** |
| Net Sharpe (annualised) | 0.610 | **0.416** |
| Lo (2002) standard error | ±0.535 | **±0.817** |
| t-statistic | 1.14 | **0.51** |
| CAGR | 0.87% | **0.64%** |
| Annualised volatility | 1.43% | **1.56%** |
| Max drawdown | −2.00% | **−1.47%** |
| Annualised turnover | 10.5x | **9.8x** |
| Trades / hit rate | 154 / 52.6% | **62 / 48.4%** |
| P(true Sharpe > 0), no deflation | 0.877 | **0.696** |

**Deflated Sharpe (applied to dev, where the best-of-36 selection happened):**

| | Raw grid | Clustered |
|---|---:|---:|
| Trial count N | 36 | 3.97 |
| Std of the 36 trial Sharpes | 0.570 | 0.570 |
| SR\* — expected best-of-N under the null | 1.224 | 0.597 |
| Observed dev Sharpe | 0.610 | 0.610 |
| **Deflated Sharpe — P(true Sharpe > 0)** | **0.121** | **0.510** |
| Survives at 95%? | **NO** | **NO** |

The dev winner's Sharpe (0.61) is **below** the 1.22 expected from the best of 36 zero-edge
strategies. Across the full grid the net Sharpe ranges from **−1.31 to +0.61** — the sign flips
with the threshold, which is the finding: a single number picked out of that range is a
statement about the picker. Frozen configuration: `z_entry 2.5 / z_exit 1.0 / formation 126
bars / no half-life filter`. Every figure regenerates via `uv run python -m stat_arb.run`.

## Questions an interviewer might ask, and where the answer lives

| Question | Answer |
|---|---|
| "Cointegration vs correlation?" | We test the *spread* for a unit root, not price correlation — and on real data KO/PEP is 0.7-correlated in returns and **not** cointegrated. Pinned in `test_pipeline_e2e.py`. |
| "In-sample or out-of-sample Sharpe?" | Out: **0.42 on a 378-bar holdout** the parameters never saw. Pairs are re-selected every 63-bar block from the formation window that ends *before* the block opens. Truncating the panel after block k leaves blocks 0..k byte-identical — pinned. |
| "How many parameters did you try?" | **36**, and they are all printed in `results/metrics.md`. That count is exactly why the Sharpe is deflated. Effective (clustered) count is **3.97** — a grid over the same pairs is not 36 independent bets. |
| "So does it work?" | **No, not demonstrably.** Holdout t = 0.51; dev deflated Sharpe 0.12. I can show you the equity curve, but I'd be quoting noise. The interesting output is the process that establishes that, not the P&L. |
| "What would make you believe it?" | A holdout t-statistic that clears 2 — which at Sharpe 0.42 needs **23 years** of daily data, not 1.5 (solve Lo's se for t = 2). Or a deflated Sharpe above 0.95 on a *smaller* grid. Longer sample and fewer trials, in that order — and note that "run it on more parameters until it works" moves the bar the wrong way. |
| "Half-life / holding period?" | Reported per pair from the OU fit — e.g. XOM/CVX reverts in ~12 trading days over 2019–21. See `half_life()`. Realised median hold under the frozen config is **4–5 bars** (6 for trades that close at the mean) — shorter than the measured half-lives, which is what a 2.5σ entry with a 1.0σ take-profit should do: it only needs the spread to travel 60% of the way back. |
| "Any bugs you found?" | Yes, and it's in the report. The first grid had `z_exit = 0.0`, and the exit rule is the band `\|z\| <= z_exit` — so that arm could never fire: no take-profit, and no re-arming after a stop. It **won** the first dev selection with **zero of its 155 trades exiting at the mean**, and showed a holdout Sharpe of 1.22. Fixed to {0.25, 0.5, 1.0}; both runs are reported, because the holdout has now been seen twice. |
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
- Deflated Sharpe is reported at **both** the raw grid size (36, conservative) and the
  **effective clustered** count (3.97) — a correlated grid is not N independent bets, and raw N
  over-deflates. Neither is flattering here, which is why both are printed.
- Sharpe is on **excess** returns — by construction, not by subtraction: a self-financing
  long-short book's P&L is already net of cash, so deducting T-bills would double-count.
- The holdout is reported even when it is unflattering, and the one time it was run twice is
  disclosed in `results/metrics.md` rather than quietly dropped.
