# PROGRESS — Statistical Arbitrage rebuild

**Status:** Phase 2 (signals + sizing + costs + backtest engine) — **COMPLETE**. Next: Phase 3 (metrics + tearsheet, then walk-forward).
**Started:** 2026-07-18 · **Last updated:** 2026-08-10
**Owner:** Opus builds · Awande defends · Fable only at whole-CV gate
**Governing docs:** `quant-stat-arb-brief.md` (this dir) + `../PORTFOLIO_BUILD_SPEC.md` §1 + Addendum A2,
**as amended by the 2026-08-10 scope decision below (which overrides the brief where they conflict).**
**Why a rebuild:** the "built" strategy was confirmed non-existent (17 Jul artifact gate); CV numbers
are unbacked until reproduced by this repo. See `../NEXT-SESSION.md`.

## Scope decision — 2026-08-10 (Awande). Simple core only.

These OVERRIDE the brief. They are labelled simplifications, decided up front, not failures —
and **the CV bullet will be rewritten to match only what is actually built.**

1. **HMM regime layer: DEFERRED.** No `regime.py`. (`hmmlearn` removed from deps to match.)
2. **The 500+ combo walk-forward sweep: DEFERRED.** The sweep is a small honest grid of
   ~30–50 combinations, and the deflated Sharpe uses that real, clustered trial count.
3. **Point-in-time S&P 500 membership: SKIPPED.** A fixed, documented universe of 57 liquid US
   large-caps (11 sectors, all continuously listed 2019-01-01 → 2026-07-31) with the
   survivorship caveat stated in `universe.py`, the README, and `data/manifest.json`.
4. Execution / paper-trading module: still SKIPPED (research is the substance).

**Consequence to state out loud, not bury:** the universe is survivorship-biased in the
**optimistic** direction — every name survived to 2026, and the delisted/acquired casualties are
exactly the ones whose spreads blow out and never revert. The reported Sharpe is an upper bound.

## Definition of done (3 observable outcomes)
1. `uv run <repro cmd>` regenerates a tearsheet with a REAL out-of-sample Sharpe and a
   COMPUTED deflated Sharpe (P[true Sharpe > 0] from the actual, clustered trial count),
   net of real transaction costs, over pinned data.
2. Pinned pytest suite passes: no-lookahead invariant, rolling-only hedge ratio,
   cointegration on synthetic cointegrated series, Kelly math, metrics vs hand-worked values.
3. Pushed to github.com/JavaMorant/trading-strategy with a "questions an interviewer will ask
   + answers" README; CV numbers updated to the REPRODUCED figures; dates made coherent (2026).

## Locked defaults (from brief + A2, as amended above)
- Universe: FIXED 57-name large-cap list; survivorship documented, not fixed (free fix named:
  `fja05680/sp500` — do not claim it is applied).
- Data: yfinance adjusted close, downloaded once, cached as parquet + SHA256-pinned manifest.
- Window: data 2019-01-01 → 2026-07-31; evaluated backtest ~2021-07 → 2026-07 (the earlier
  2.5 years exist purely to feed formation windows, so day one is not fitted on its own future).
- Sizing: fractional/capped Kelly default (full Kelly uninvestable).
- Costs: explicit bps + slippage; report gross AND net.
- Deflated Sharpe: effective/CLUSTERED trial count, not raw N of a correlated grid (A2).
- Sharpe on EXCESS returns over T-bills (A2 — ~5% cash rates matter over this window).

## Phase log
- [x] Phase 0 — scaffold, uv env (py3.12), git init, repo structure ✓ 2026-07-18
- [x] **Phase 1 — data loader + universe + cointegration, proven on known pairs ✓ 2026-08-10**
      - [x] `cointegration.py` — Engle-Granger (proper MacKinnon N=2 crit values), OLS hedge
            ratio, OU half-life, I(1) precondition check, both-directions helper.
            REVIEWED (quant-analyst adversarial pass) + all 10 findings applied. 11 pinned tests.
      - [x] `universe.py` — 57 tickers × 11 GICS sectors, sector-tagged, within-sector candidate
            pair generation (108 candidates). Survivorship caveat + the "why within-sector only"
            multiple-comparisons argument in the module docstring. 8 tests.
      - [x] `data.py` — yfinance adjusted-close loader, parquet cache, `data/manifest.json`
            (tickers, range, row count, SHA256). Loud `DataError` on: missing ticker, late start,
            early end, thin coverage, interior gap longer than the ffill limit, non-positive
            price, too-short panel, SHA mismatch, uncovered request. 19 tests.
      - [x] Snapshot pinned: **1905 rows × 57 tickers, 2019-01-02 → 2026-07-31**,
            sha256 `d9b3656def5bede779c802dedeecc413055f60bc112077d4d91d103c366e9a28`.
      - [x] End-to-end proof on real prices (`test_pipeline_e2e.py`, 7 tests) — see below.
      - [x] Hermetic suite: unit tests never import yfinance and pass with `data/` absent;
            the one downloading test is `-m network`, opt-in, and also verified passing.
- [x] **Phase 2 — signals + sizing + costs + backtest engine ✓ 2026-08-10**
      - [x] `signals.py` — rolling-window hedge ratio (β/α/σ fitted on the window **ending at
            t-1**, applied to prices at t, so the residual is genuinely out-of-sample),
            z-score entry/exit, hard stop, half-life-based time stop, one-bar execution lag.
            Stops **disarm** the pair until the spread returns inside `z_exit` — without that,
            a "stop" re-enters every bar all the way down. 16 tests.
      - [x] `costs.py` — commission + half-spread bps, charged per leg on every position change.
            2.5 bps/side → **10 bps per completed pair round trip**. Impact, borrow/financing and
            fill uncertainty are documented exclusions *with magnitudes*. 5 tests.
      - [x] `sizing.py` — fractional, capped Kelly (f\* = μ/σ²) from a trailing formation window,
            floored at 0 (negative edge ⇒ don't trade, never trade inverted). 11 tests.
      - [x] `backtest.py` — vectorised daily MTM, hedge-ratio-neutral legs, equal-risk portfolio,
            returns series + trade ledger. 23 tests.
      - [x] Pinned invariants: costs strictly reduce returns *on every bar* and monotonically
            across a cost grid; byte-for-byte determinism, independent of pair ordering; future
            prices cannot move any past return, exposure or closed trade; trade ledger reconciles
            to the return series to 1e-12.
      - [x] End-to-end proof on real prices (`test_backtest_e2e.py`, 8 tests) — see below.
- [ ] Phase 3 — metrics + tearsheet (equity curve, CAGR/Sortino/maxDD/turnover)
- [ ] Phase 4 — walk-forward optimisation (252-day, ~30–50 combos — see scope decision)
- [ ] Phase 5 — Monte Carlo robustness + deflated Sharpe + honest README
- [ ] Ship — push to trading-strategy; update CV to reproduced numbers; defensibility walkthrough
- ~~Phase — HMM regime layer~~ **DEFERRED 2026-08-10**

## Real numbers produced so far (Phase 1, log prices, 2019-01-02 → 2021-12-31, n=757)

Pinned in `tests/test_pipeline_e2e.py` against the committed fixture.

| Pair | Sector | EG direction | β (log) | EG p | Half-life | Cointegrated? |
|---|---|---|---|---|---|---|
| XOM/CVX | Energy | CVX ~ XOM | 0.627 | 0.0073 | 12.4 d | **yes** |
| UNP/CSX | Industrials | UNP ~ CSX | 0.879 | 0.0051 | 17.7 d | **yes** |
| KO/PEP | Consumer Staples | KO ~ PEP | 0.683 | 0.167 | 33.6 d | **no** |

**KO/PEP — the textbook pairs example — is not cointegrated over this window, while its returns
are 0.74 correlated.** That is the honest result and it is pinned deliberately: it is the
cointegration-≠-correlation trap demonstrated on real prices instead of asserted in a docstring.

## Real numbers produced so far (Phase 2, same fixture, z 2.0/0.5/4.0, 252-day formation)

Pinned in `tests/test_backtest_e2e.py`. **NOTHING HERE IS QUOTABLE — see the caveat below.**

| Book | Trades | Gross | Net | Net Sharpe | Vol | Cost |
|---|---|---|---|---|---|---|
| CVX~XOM | 6 | +6.86% | +6.56% | 0.683 | 4.8% | 31 bps |
| CSX~UNP | 3 | +6.74% | +6.58% | 0.661 | 5.0% | 16 bps |
| KO~PEP | 6 | +11.94% | +11.64% | 0.821 | 7.1% | 31 bps |
| **Portfolio (equal-risk)** | **15** | **+9.72%** | **+9.47%** | **1.081** | **4.6%** | **24 bps** |

483 live days, 2020-02-04 → 2021-12-31. Cost drag = 0.026 of Sharpe. Exits: 12 at the mean,
2 hard stops (both Feb–Mar 2020, the COVID spread blowout), 1 open at the end. Hit rate 80%.

**Why none of it is quotable, stated before anyone asks:**

1. **In-sample twice over.** The pairs were selected by running the Phase 1 cointegration test
   over this very window, and the window is the pre-backtest *formation* era. The evaluated
   backtest (2021-07 → 2026-07) does not exist yet.
2. **The Sharpe is not distinguishable from zero.** Lo (2002): se(S) = √((1 + S²/2)/T) → at
   S = 1.08 over 483 observations, **se ≈ 0.72**. The honest statement is **1.08 ± 0.72, t ≈ 1.5**
   — before any deflation for trials tried. Fifteen trades is not evidence of edge.
3. **KO/PEP, the pair that FAILED the cointegration test, made the most money (+11.9%).** Pinned
   deliberately. Select pairs on backtest P&L instead of on a stationarity test and this is the
   pair you keep — it is the trap the whole method exists to avoid, caught live on real prices.
   Its spread has no reason to persist out of sample, and the honest expectation is that it won't.

## Verification (Phase 2)
- `uv run pytest` → **108 passed, 2 deselected** in ~4.5s (was 45 after Phase 1).
- `uv run pytest -m network` → **2 passed** (opt-in live download).
- `uv run ruff check .` → clean.
- Hermeticity re-proved after Phase 2: suite run with `data/` moved away, asserting
  `'yfinance' not in sys.modules` afterwards → 108 passed, yfinance never imported.

## Bug found and fixed during Phase 2 (worth knowing, not worth burying)

The first equal-risk implementation weighted pairs by the inverse volatility of their **realised
gross P&L**. That is wrong in two directions at once: flat days deflate a quiet pair's measured
volatility and therefore *inflate* its 1/σ weight (paying a pair for not trading), and a pair
flat for the whole lookback has a measured vol of exactly zero, so it receives **no capital on
the very bar it finally signals**. Caught by counting in-position-at-zero-weight bars. Fixed by
weighting on each pair's **unit-exposure spread return** — the risk of the position, not of the
timing — and pinned at zero starved bars by `test_portfolio_never_holds_a_position_at_zero_weight`.
- `uv run ruff format --check` is NOT clean and never has been in this repo (`cointegration.py`
  predates and fails it too). `ruff check` is the standard here; don't reformat the reviewed file
  just to make a checker happy.

## Open items / notes
- **Fixture drift is expected, not a bug.** Adjusted closes are revised on every dividend, so
  `tests/fixtures/prices_fixture.csv` will slowly diverge from a live pull. The network test
  tolerates 1%; if it exceeds that, re-cut the fixture and re-pin the p-values in one commit.
- The file SHA256 detects a changed/corrupted local cache. It is not a portable content hash —
  a different pyarrow version can write the same numbers to different bytes. Say "re-verify",
  not "the data changed", on a mismatch.
- ~~Phase 2 must add the invariant this layer cannot: that a *trading decision's* hedge ratio is
  fitted only on data up to that decision.~~ **DONE** — `signals.rolling_hedge` fits β/α/σ on the
  window ending at t-1 and applies them to the price at t; pinned by
  `test_rolling_hedge_matches_an_explicit_per_bar_ols_fit` (vs an explicit per-bar OLS loop) and
  `test_future_prices_cannot_change_past_pnl` (mutate the panel after bar k, nothing before moves).
- Universe selection is itself a look-ahead (knowing in 2026 which names stayed liquid). Separate
  from, and not fixed by, the in-code no-lookahead discipline. Say so before being asked.
- **Pair selection is still a look-ahead in the current e2e numbers.** Phase 1 chose the pairs on
  the whole fixture window. The walk-forward (Phase 4) is what fixes it: pairs must be re-selected
  inside each training window and traded only in the test window that follows.
- **Two costs are excluded by name, not by accident**, and both are in `costs.py`'s docstring:
  market impact (no notion of order size vs ADV) and borrow/financing on the short leg
  (~25–50 bps/yr GC on US mega-caps). Also excluded: the ~25 bps/yr of leg-weight drift the
  constant-weight vectorised P&L does not charge (sized and named in `backtest.py`).
- **The rolling hedge ratio is genuinely unstable** — pinned as a property, not smoothed away.
  Net dollar exposure on real XOM/CVX reaches ~0.6 of gross because β wanders. This is why the
  book is described as *hedge-ratio neutral*, never as *dollar neutral*: legs sized (1, −β) are
  equal-dollar only when β = 1. Do not let the CV say "dollar-neutral" unqualified.

## Next step
Phase 3 — `metrics.py` (CAGR, Sharpe + its standard error, Sortino, maxDD, hit rate, turnover
against hand-worked examples) and a tearsheet/equity curve over the **real** evaluated window
(2021-07 → 2026-07) using the full 57-name snapshot rather than the 6-ticker fixture. Then
Phase 4's walk-forward, which is what turns these in-sample numbers into an OOS Sharpe.
