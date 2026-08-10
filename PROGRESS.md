# PROGRESS — Statistical Arbitrage rebuild

**Status:** Phase 1 (data + universe + cointegration) — **COMPLETE**. Next: Phase 2 (signals + costs + single-pair backtest).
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
- [ ] Phase 2 — signals + costs + single-pair backtest (clean equity curve)
- [ ] Phase 3 — portfolio of pairs + metrics + tearsheet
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

## Verification (Phase 1)
- `uv run pytest -q` → **45 passed, 2 deselected** in ~3s.
- `uv run pytest -m network` → **2 passed** (opt-in live download).
- `uv run ruff check .` → clean.
- Hermeticity proved by running the suite with `data/` moved away and asserting
  `'yfinance' not in sys.modules` afterwards: 45 passed, yfinance never imported.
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
- Phase 2 must add the invariant this layer cannot: that a *trading decision's* hedge ratio is
  fitted only on data up to that decision (rolling/expanding). `cointegration.py`'s no-lookahead
  test only proves the functions don't reach past the window they are handed.
- Universe selection is itself a look-ahead (knowing in 2026 which names stayed liquid). Separate
  from, and not fixed by, the in-code no-lookahead discipline. Say so before being asked.

## Next step
Phase 2 — `signals.py` (spread z-score, entry/exit/stop, parameterised) + `costs.py` (explicit
bps commission + slippage) + a single-pair backtest on XOM/CVX with a clean equity curve, gross
and net, and a pinned rolling-hedge-ratio no-lookahead test.
