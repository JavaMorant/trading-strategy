# PROGRESS — Statistical Arbitrage rebuild

**Status:** Phases 3–5 (metrics + walk-forward + deflated Sharpe + results) — **COMPLETE**.
**The headline number exists and it is honest: holdout Sharpe 0.42 ± 0.82 (t = 0.51); the
best-of-36 dev configuration has a deflated Sharpe of 0.12 and does NOT survive.** The strategy
has no demonstrated edge, and that is the reportable finding. Next: rewrite the CV bullet to the
process-led framing (`PORTFOLIO_BUILD_SPEC` §1 Variant B), then ship.
**Started:** 2026-07-18 · **Last updated:** 2026-08-11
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
- Deflated Sharpe: report BOTH the raw N (36, conservative) and the effective/CLUSTERED count
  (A2). Delivered as N = 36 and N_eff = 3.97; neither survives, so the choice does not carry
  the conclusion.
- Sharpe on EXCESS returns (A2 — ~5% cash rates matter over this window). Delivered **by
  construction, not by subtraction**: a self-financing long-short book's P&L is already net of
  cash, so deducting T-bills would double-count. Do not let the CV say "minus the risk-free
  rate" — the correct sentence is "already an excess return".

## Phase log
- [x] Phase 0 — scaffold, uv env (py3.12), git init, repo structure ✓ 2026-07-18
- [x] **Phase 1 — data loader + universe + cointegration, proven on known pairs ✓ 2026-08-10**
      - [x] `cointegration.py` — Engle-Granger (proper MacKinnon N=2 crit values), OLS hedge
            ratio, OU half-life, I(1) precondition check, both-directions helper.
            REVIEWED (quant-analyst adversarial pass) + all 10 findings applied. 11 pinned tests.
      - [x] `universe.py` — 57 tickers × 11 GICS sectors, sector-tagged, within-sector candidate
            pair generation (123 candidates). Survivorship caveat + the "why within-sector only"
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
            2.5 bps/side → **5 bps per completed pair round trip** per unit of gross notional
            (corrected 2026-08-11 — see below; it was wrongly stated as 10). Impact,
            borrow/financing and fill uncertainty are documented exclusions *with magnitudes*.
            6 tests.
      - [x] `sizing.py` — fractional, capped Kelly (f\* = μ/σ²) from a trailing formation window,
            floored at 0 (negative edge ⇒ don't trade, never trade inverted). 11 tests.
      - [x] `backtest.py` — vectorised daily MTM, hedge-ratio-neutral legs, equal-risk portfolio,
            returns series + trade ledger. 23 tests.
      - [x] Pinned invariants: costs strictly reduce returns *on every bar* and monotonically
            across a cost grid; byte-for-byte determinism, independent of pair ordering; future
            prices cannot move any past return, exposure or closed trade; trade ledger reconciles
            to the return series to 1e-12.
      - [x] End-to-end proof on real prices (`test_backtest_e2e.py`, 8 tests) — see below.
- [x] **Phase 3 — `metrics.py` + tearsheet ✓ 2026-08-11**
      - [x] CAGR, annualised Sharpe, Lo (2002) standard error, max drawdown (on COMPOUNDED
            equity, signed), annualised turnover, hit rate, `PerformanceSummary`.
      - [x] **Deflated Sharpe (Bailey & López de Prado 2014), computed not claimed:**
            `expected_max_sharpe` (SR\* from the trial-Sharpe spread), `psr_from_moments`,
            `deflated_sharpe_ratio`, `probabilistic_sharpe_ratio`, `effective_trial_count`.
      - [x] 26 tests hand-worked against the published formula, not against first output:
            SR\* at N=2 and N=36 to 8 dp, the full PSR arithmetic (z = 0.99750934 →
            0.84074133), PSR = 0.5 exactly when observed == benchmark, and the identity that
            under normality the PSR is Lo's t-test with T−1.
      - [x] Units enforced: all public Sharpes annualised, DSR algebra per-period, conversion
            internal, `expected_max_sharpe` pinned linear in its input so units cannot drift.
      - [x] `PortfolioBacktest.turnover` added, pinned to reconcile exactly to portfolio cost.
- [x] **Phase 4 — `walkforward.py` + the 36-combo grid ✓ 2026-08-11**
      - [x] 63-bar blocks; pairs re-selected each block by Engle-Granger over the formation
            window ending BEFORE the block opens; hedge ratio re-fitted bar by bar within it.
      - [x] `backtest_pair(trade_from=...)` so every block opens FLAT — a position carried in
            from formation is a position on a pair not yet selected. Pinned two ways: every
            block's opening bar earns exactly 0.0, and truncating the panel after block k
            leaves blocks 0..k byte-identical.
      - [x] `PairScanner` memoises scans per (window, formation), so 36 configs share 40 scans
            and every config sees the identical scan. 22 tests.
- [x] **Phase 5 — `run.py`, the single entry point ✓ 2026-08-11**
      - [x] `uv run python -m stat_arb.run` → `results/metrics.md` + `results/equity_curve.png`
            in ~80s from cached data, deterministic.
      - [x] Dev (70%) / holdout (30%) protocol: 36 configs on dev, freeze the best by NET dev
            Sharpe, ONE holdout run. Deflate dev at raw N and clustered N.
- [ ] Ship — rewrite the CV bullet to the process-led framing; defensibility walkthrough
- ~~Phase — HMM regime layer~~ **DEFERRED 2026-08-10**
- ~~Phase — Monte Carlo robustness~~ **DROPPED 2026-08-11** — the Lo standard error and the
  deflated Sharpe already carry the uncertainty, and both say the same thing. A bootstrap CI
  around a t = 0.51 point estimate would add a third way to say "not significant".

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

## THE RESULT (Phases 3–5, full 57-name snapshot, `results/metrics.md`)

Evaluated window 2021-07-01 → 2026-07-09, 20 blocks of 63 bars. Dev = first 14 blocks (882
bars), holdout = last 6 (378 bars). 36 configurations on dev; the winner run **once** on holdout.
Frozen configuration: `z_entry 2.5 / z_exit 1.0 / formation 126 / half-life filter off`.

| | Dev (best of 36) | **Holdout (frozen)** |
|---|---:|---:|
| Net Sharpe | 0.610 | **0.416** |
| Lo s.e. / t | ±0.535 / 1.14 | **±0.817 / 0.51** |
| CAGR | 0.87% | **0.64%** |
| Vol | 1.43% | **1.56%** |
| Max drawdown | −2.00% | **−1.47%** |
| Turnover | 10.5x/yr | **9.8x/yr** |
| Trades / hit rate | 154 / 52.6% | **62 / 48.4%** |
| PSR vs zero | 0.877 | **0.696** |

**Deflated Sharpe on the dev winner:** trial-Sharpe std 0.570 → SR\* = **1.224** at raw N = 36
(and 0.597 at the clustered N_eff = 3.97). Observed dev Sharpe 0.610. **DSR = 0.121 (raw) /
0.510 (clustered). It does not survive at 95% either way.**

**The dev winner scored 0.61 against a null benchmark of 1.22** — i.e. below what the best of 36
zero-edge strategies would show. Across the grid the net Sharpe runs from **−1.31 to +0.61**: the
sign flips with the threshold. That spread is the finding.

**Say this out loud, in this order:** the out-of-sample Sharpe is 0.42, its standard error is
0.82, so it is not distinguishable from zero; the best of 36 tries does not survive deflation;
therefore the honest conclusion is *no demonstrated edge*, and the deliverable is the process
that establishes it. Do not quote 0.42 as if it were an edge.

## Bug found and disclosed during Phase 4 (the one worth telling in an interview)

The first committed grid used `z_exit ∈ {0.0, 0.5, 1.0}`. The exit rule is the band
`|z| <= z_exit`, so the **0.0 arm can never fire** on float data: no take-profit, and — because
the same threshold gates the re-arm branch — no re-arming after a stop either. Twelve of the 36
configurations were therefore "hold until stopped out or the block ends", and **one of them won
the dev selection with zero of its 155 trades ever exiting at the mean**, showing a holdout
Sharpe of 1.216.

Caught by counting exit reasons on the **dev** ledger, not by looking at the holdout. Grid changed
to `{0.25, 0.5, 1.0}`; both runs are reported in `results/metrics.md`, because **the holdout has
now been evaluated twice** and hiding the first run would be the same category of omission as an
undeclared trial count. Pinned by two tests: `Z_EXIT_GRID` may not contain 0.0, and every
configuration must produce real `exit` events on real prices.

Note the direction: fixing the bug took the holdout Sharpe from 1.22 down to 0.42. The flattering
number was the broken one.

## Verification (Phases 3–5)
- `uv run pytest` → **159 passed, 2 deselected** in ~9s (was 108 after Phase 2, 156 pre-review).
- `uv run ruff check .` → clean.
- `uv run python -m stat_arb.run` → 69s, wrote `results/metrics.md` + `results/equity_curve.png`;
  re-run reproduced identical numbers (nothing in the pipeline is random).
- Chart inspected as a rendered PNG, not assumed: two label collisions and a duplicated
  drawdown tick (`-1%, -1%, -2%, -2%`) were found by looking at it and fixed.

## Adversarial review round 2 — 6 findings, all fixed 2026-08-11

An external review of the whole branch found six defects. All six are fixed; two moved real
numbers, so `results/` and the README were regenerated and the holdout is now on its **third**
computation (disclosed in the report's protocol note, which now tabulates all three looks).

| # | File | Defect | Fix |
|---|---|---|---|
| 1 | `costs.py` | `pair_round_trip_bps` returned `4 × per_side` = **10 bps** and the docstring, README, report, PROGRESS and a pinned test all repeated it. Wrong by 2×: legs are normalised to \|w_y\|+\|w_x\| = 1, so a round trip moves **2** units of gross, not 4. Measured on the engine: 2.06 units = 5.16 bps. | Property → `2 × per_side` = **5 bps**; new test reconciles it against the engine's own turnover on real prices, so the docstring cannot drift from the arithmetic again. |
| 2 | `backtest.py` | **41% of ledger rows (63/154 dev) had `exit_event == ''`.** All were positions closed by `rolling_fractional_kelly` returning 0.0 while the signal still wanted them on. `signals.py` claimed "every trade can say why it ended"; 41% said nothing, and `''` is documented as "a quiet bar". | Ledger now labels them **`size_floor`**. Blank exit reasons are impossible and pinned as such. Hold-time stats can now be split: mean-exits hold 6 bars, size-floor exits 3 — the README's "4–5 bars is what the threshold geometry does" story was false and is corrected. |
| 3 | `backtest.py` | **The "every block opens FLAT" invariant was false in the shipped run.** `trade_from` masked `held`, so the bar AT `trade_from` kept `decided[t0−1]` — a position decided before the pair was selected. **4 of 20 blocks** (steps 12, 13, 17, 18 — 2 of 6 holdout blocks) opened already in a position. `test_walkforward.py` asserted the invariant and passed, because the 6-ticker fixture never lands a decision on a block boundary. | One-line fix: mask `decided`, not `held`. Verified 0/20 blocks now inherit. New test at `backtest_pair` level **constructs** the case instead of hoping the fixture contains it; the weak walk-forward test now also checks opening-bar turnover and its docstring says outright that it is the weak one. |
| 4 | `run.py` | The report disclosed "run twice" and then labelled the same number **"run once"** in the headline table, the chart annotation and two README lines. | Every label now says **"repeated look"**. The protocol note is a 3-row table of *every* evaluation with real numbers, and the strongest defence — the grid fix moved the holdout **down** 1.22 → 0.42, so it cannot have been outcome-driven — is stated next to the number instead of buried here. |
| 5 | `metrics.py` | The clustered deflated Sharpe **double-counts the correlation adjustment**: SR\* = σ_SR × f(N), and σ_SR is the sample std of realised trial Sharpes, which already collapses when trials are correlated. Shrinking N as well lowers the null benchmark twice — SR\* halves, DSR quadruples. Docs presented N_eff = 3.97 as the *more accurate* figure. | Framing reversed everywhere: raw N is the **headline** (it is what the paper specifies), clustered is an **anti-conservative sensitivity**. The DSR algebra itself was checked and is correct — this was a docs/labelling defect, not a maths one. |
| 6 | `run.py` | `EVAL_START` discarded ~20% of the evaluable sample on a stated reason that is **factually wrong** — burn-in is 378 bars (2020-07-02), not 629, so no configuration would have had a partial formation window. | Comment replaced with the true argument: the excluded year is the post-COVID snap-back that would most likely have *flattered* the strategy, so the exclusion is conservative **by judgement**. Registered in the report's caveats as a researcher degree of freedom sitting outside N = 36, alongside the other frozen-but-chosen knobs. |

**Numbers that moved** (findings 2 and 3 touch P&L; the frozen config `e2.5/x1/f126/--` did not
change): dev Sharpe 0.610 → **0.584**, holdout Sharpe 0.416 → **0.457** (t 0.51 → **0.56**),
holdout max DD −1.47% → **−1.38%**, PSR 0.696 → **0.713**, DSR (raw N) 0.121 → **0.124**,
SR\* 1.224 → **1.191**. **No conclusion changes** — nothing clears 95%, and the honest reading is
still "no demonstrated edge".

## Doc bug fixed 2026-08-11
`universe.py` claimed **108** within-sector candidate pairs. The real number is **123**
(5·C(6,2) + 3·C(5,2) + 3·C(4,2) = 75+30+18). Nobody had ever run it. Now pinned as a literal in
`test_universe.py`, because the count is quoted in the multiple-comparisons argument.

## Next step
**Ship.** (1) Rewrite the CV bullet to the process-led framing — the claim is the *method*
(walk-forward + deflated Sharpe + a holdout discipline that caught three of its own bugs),
never an edge; quote the deflated Sharpe (0.12), not 0.46. Note the bullet must NOT say
"single-look holdout" — the holdout has been computed three times and the report says so.
(2) Whole-CV Fable gate before applications. Everything the bullet needs is in `README.md` and
`results/metrics.md`.
