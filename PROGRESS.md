# PROGRESS — Statistical Arbitrage rebuild

**Status:** Phase 0 (scaffold + environment) — in progress
**Started:** 2026-07-18
**Owner:** Opus builds · Awande defends · Fable only at whole-CV gate
**Governing docs:** `quant-stat-arb-brief.md` (this dir) + `../PORTFOLIO_BUILD_SPEC.md` §1 + Addendum A2
**Why a rebuild:** the "built" strategy was confirmed non-existent (17 Jul artifact gate); CV numbers
are unbacked until reproduced by this repo. See `../NEXT-SESSION.md`.

## Definition of done (3 observable outcomes)
1. `uv run <repro cmd>` regenerates a tearsheet with a REAL out-of-sample Sharpe and a
   COMPUTED deflated Sharpe (P[true Sharpe > 0] from the actual, clustered trial count),
   net of real transaction costs, over pinned data.
2. Pinned pytest suite passes: no-lookahead invariant, rolling-only hedge ratio,
   cointegration on synthetic cointegrated series, Kelly math, metrics vs hand-worked values.
3. Pushed to github.com/JavaMorant/trading-strategy with a "questions an interviewer will ask
   + answers" README; CV numbers updated to the REPRODUCED figures; dates made coherent (2026).

## Locked defaults (from brief + A2)
- Universe: point-in-time S&P 500 (MIT `fja05680/sp500`); document survivorship if it fails.
- Data: yfinance, downloaded once, committed as a pinned snapshot + SHA (free data drifts).
- Window: 5-year pinned. Sharpe on EXCESS returns over T-bills (A2 — ~5% cash rates matter).
- Sizing: fractional/capped Kelly default (full Kelly uninvestable).
- Costs: explicit bps + slippage; report gross AND net.
- Deflated Sharpe: effective/CLUSTERED trial count, not raw N of a correlated grid (A2).
- Execution/paper-trading module: SKIPPED for now (research is the substance).

## Phase log
- [x] Phase 0 — scaffold, uv env (py3.12), git init, repo structure ✓ 2026-07-18
- [~] Phase 1 — data loader + universe + cointegration, proven on known pairs
      - [x] cointegration.py — Engle-Granger (proper MacKinnon N=2 crit values), OLS hedge
            ratio, OU half-life, I(1) precondition check, both-directions helper.
            REVIEWED (quant-analyst adversarial pass) + all 10 findings applied:
              · added the real no-lookahead test the docstring promised
              · added is_i1() precondition (both legs must be I(1)) + surfaced on result
              · fixed half-life formula/test mismatch (-ln2/b, matching expected & docstring)
              · documented small-sample short-bias in half-life
              · multi-seed rejection-RATE test (was a lucky single seed)
              · cross-check ADF now regression="n" (isolates the crit-value effect)
              · replaced vacuous assert; degenerate-x guard; both-directions helper
            11 pinned tests green, ruff clean.
      - [ ] universe.py (point-in-time S&P 500 via fja05680/sp500 + survivorship fallback)
      - [ ] data.py (yfinance loader, pinned snapshot + SHA)
      - [ ] prove end-to-end on 2-3 known real pairs (e.g. KO/PEP, XOM/CVX)
- [ ] Phase 2 — signals + costs + single-pair backtest (clean equity curve)
- [ ] Phase 3 — portfolio of pairs + metrics + tearsheet
- [ ] Phase 4 — walk-forward optimisation (252-day, 500+ combos)
- [ ] Phase 5 — HMM regime layer (measure drawdown delta)
- [ ] Phase 6 — Monte Carlo robustness + deflated Sharpe + honest README
- [ ] Ship — push to trading-strategy; update CV to reproduced numbers; defensibility walkthrough

## Open items / notes
- (none yet)
