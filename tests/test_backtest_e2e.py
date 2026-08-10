"""End-to-end: committed price fixture -> rolling hedge -> signals -> costs -> P&L.

This is the Phase 2 proof. It runs REAL adjusted closes through the actual engine and pins what
comes out, including the parts that are unflattering.

## Read this before quoting a single number from this file

These are **not** the out-of-sample results. Everything here is in-sample twice over:

  1. **The pairs were chosen on this window.** Phase 1 ran the cointegration test over the whole
     757-day fixture and picked the pairs that passed. Trading them back over the same window is
     selection lookahead — separate from, and not fixed by, the no-lookahead discipline the
     engine enforces bar by bar.
  2. **The window is the formation era** (2019-2021), which exists to feed formation windows for
     a 2021-07 start. The evaluated backtest is 2021-07 -> 2026-07 and does not exist yet.

Fifteen trades over 483 live days is a sample from which nothing can be concluded — the standard
error on the Sharpe below is larger than most people's idea of a good Sharpe. That is pinned too,
as a number, at the bottom. The purpose of this file is to prove the ENGINE runs end to end on
real prices and that its arithmetic reconciles; the purpose is not the P&L.
"""

from __future__ import annotations

import numpy as np
import pytest

from stat_arb.backtest import backtest_pair, backtest_portfolio
from stat_arb.costs import CostModel
from stat_arb.signals import SignalParams

PAIRS = [("CVX", "XOM"), ("CSX", "UNP"), ("KO", "PEP")]
# The textbook defaults, deliberately NOT tuned here. Tuning happens once, in the walk-forward
# grid, where every combination tried is counted towards the deflated Sharpe's trial count.
PARAMS = SignalParams(z_entry=2.0, z_exit=0.5, z_stop=4.0)
WINDOW = 252


def _annualised_sharpe(returns) -> float:
    """Mean/std * sqrt(252). No risk-free subtraction: a self-financing long-short book's P&L is
    already an excess return over cash (see `backtest.py`), so subtracting T-bills would
    double-count — which is the opposite of the usual error, and worth being able to explain.
    """
    return float(returns.mean() / returns.std() * np.sqrt(252))


def _sharpe_standard_error(sharpe_ann: float, n_obs: int) -> float:
    """Lo (2002) standard error of an estimated Sharpe under iid returns:
    se(S) = sqrt((1 + S^2/2) / T), computed per period and annualised."""
    s_period = sharpe_ann / np.sqrt(252)
    return float(np.sqrt((1.0 + 0.5 * s_period**2) / n_obs) * np.sqrt(252))


def test_engine_runs_every_phase_1_pair_end_to_end(prices):
    for y, x in PAIRS:
        res = backtest_pair(prices, y, x, window=WINDOW, params=PARAMS)
        live = res.signals["beta"].notna()
        assert int(live.sum()) == 505, "757 fixture rows minus a 252-bar formation window"
        assert len(res.trades) > 0
        assert res.gross_returns.notna().all() and res.net_returns.notna().all()
        assert res.trades["net_return"].sum() == pytest.approx(res.net_returns.sum(), abs=1e-12)


def test_pinned_single_pair_results(prices):
    """The per-pair numbers, pinned so a refactor cannot move them silently."""
    expected = {
        # pair          trades  gross     net       net Sharpe
        ("CVX", "XOM"): (6, 0.0686, 0.0656, 0.683),
        ("CSX", "UNP"): (3, 0.0674, 0.0658, 0.661),
        ("KO", "PEP"): (6, 0.1194, 0.1164, 0.821),
    }
    for (y, x), (n_trades, gross, net, sharpe) in expected.items():
        res = backtest_pair(prices, y, x, window=WINDOW, params=PARAMS)
        live = res.signals["beta"].notna()
        assert len(res.trades) == n_trades
        assert res.gross_returns.sum() == pytest.approx(gross, abs=5e-4)
        assert res.net_returns.sum() == pytest.approx(net, abs=5e-4)
        assert _annualised_sharpe(res.net_returns[live]) == pytest.approx(sharpe, abs=5e-3)


def test_the_non_cointegrated_pair_made_the_most_money(prices):
    """The most useful result in this file, and the least comfortable.

    KO/PEP is the pair Phase 1 pinned as **not cointegrated** (EG p = 0.167) over exactly this
    window. Traded with the same z-score rules it returns +11.9% — the BEST of the three, ahead
    of both pairs that passed the test.

    What that does and does not mean:
      * It does not mean the cointegration filter is useless. It means P&L over 6 trades and two
        years cannot distinguish a real spread from a lucky one, which is the entire reason this
        project ends in a deflated Sharpe rather than an equity curve.
      * It is a live demonstration of the trap the whole method exists to avoid: if you select
        pairs by backtest P&L instead of by a stationarity test, THIS is the pair you keep.
      * Judged by its own p-value, KO/PEP has no stationary spread, so its mean reversion has no
        reason to persist out of sample. The honest expectation is that it does not.

    Pinned so the finding survives contact with a tidier future version of this repo.
    """
    results = {
        f"{y}~{x}": backtest_pair(prices, y, x, window=WINDOW, params=PARAMS).net_returns.sum()
        for y, x in PAIRS
    }
    assert max(results, key=results.get) == "KO~PEP"
    assert results["KO~PEP"] > results["CVX~XOM"]
    assert results["KO~PEP"] > results["CSX~UNP"]


def test_pinned_portfolio_results(prices):
    pf = backtest_portfolio(prices, PAIRS, window=WINDOW, params=PARAMS)
    live = pf.weights.sum(axis=1) > 0
    assert int(live.sum()) == 483
    assert str(pf.weights.index[live][0].date()) == "2020-02-04"
    assert str(pf.weights.index[live][-1].date()) == "2021-12-31"

    assert len(pf.trades) == 15
    assert pf.gross_returns.sum() == pytest.approx(0.0972, abs=5e-4)
    assert pf.net_returns.sum() == pytest.approx(0.0947, abs=5e-4)
    assert pf.costs.sum() == pytest.approx(0.0024, abs=2e-4)

    gross_sharpe = _annualised_sharpe(pf.gross_returns[live])
    net_sharpe = _annualised_sharpe(pf.net_returns[live])
    assert gross_sharpe == pytest.approx(1.106, abs=5e-3)
    assert net_sharpe == pytest.approx(1.081, abs=5e-3)
    # Costs cost 0.026 of Sharpe here. Small — because 15 trades over two years is barely any
    # turnover. A parameter set that trades ten times as often pays ten times as much, which is
    # why the walk-forward grid has to be scored NET, never gross.
    assert gross_sharpe - net_sharpe == pytest.approx(0.026, abs=5e-3)

    # Diversification is doing real work: three pairs at ~5% vol each combine to ~4.6%.
    assert float(pf.net_returns[live].std() * np.sqrt(252)) == pytest.approx(0.046, abs=3e-3)


def test_the_headline_sharpe_is_not_statistically_distinguishable_from_zero(prices):
    """The number that has to be said out loud before the Sharpe is.

    Lo (2002): se(S) = sqrt((1 + S^2/2)/T). At S = 1.08 over 483 daily observations the standard
    error is ~0.72, so the honest statement is "1.08 +/- 0.72" — a t-statistic of ~1.5, which
    does not reject a true Sharpe of zero at any conventional level.

    This is BEFORE any deflation for the number of parameter combinations tried. A two-year
    in-sample backtest of a strategy that took fifteen positions is not evidence of edge, and the
    correct response to being asked "is that Sharpe good?" is this interval, not the point.
    """
    pf = backtest_portfolio(prices, PAIRS, window=WINDOW, params=PARAMS)
    live = pf.weights.sum(axis=1) > 0
    sharpe = _annualised_sharpe(pf.net_returns[live])
    se = _sharpe_standard_error(sharpe, int(live.sum()))
    assert se == pytest.approx(0.72, abs=0.05)
    t_stat = sharpe / se
    assert t_stat == pytest.approx(1.5, abs=0.15)
    assert t_stat < 1.96, "if this ever exceeds 1.96 on 2 years of data, suspect the code first"


def test_trade_statistics_are_what_a_pairs_book_should_look_like(prices):
    pf = backtest_portfolio(prices, PAIRS, window=WINDOW, params=PARAMS)
    trades = pf.trades
    # High hit rate, small wins, occasional larger loss — the mean-reversion payoff shape. A
    # pairs book that wins 80% of the time is normal; it is the LOSS distribution that kills it,
    # which is what the hard stop is for.
    assert (trades["net_return"] > 0).mean() == pytest.approx(0.80, abs=0.07)
    counts = trades["exit_event"].value_counts().to_dict()
    assert counts["exit"] == 12, "most trades should close at the mean, not at the stop"
    assert counts["stop"] == 2
    assert counts["end_of_sample"] == 1, "one position is still open when the fixture ends"
    # The two stops are the COVID crash (Feb-Mar 2020) — the spread blew through 4 sigma rather
    # than reverting. That the hard stop fires there, and not in quiet markets, is the check
    # that it is doing its job.
    stops = trades[trades["exit_event"] == "stop"]
    assert stops["exit_date"].min().year == 2020
    assert (stops["net_return"] < 0).all()


def test_holding_periods_are_consistent_with_the_measured_half_lives(prices):
    """Phase 1 measured XOM/CVX reverting in ~12 trading days and UNP/CSX in ~18. If the realised
    holding periods were wildly longer, the OU model underlying the whole strategy would be
    describing something the trades are not actually doing."""
    pf = backtest_portfolio(prices, PAIRS, window=WINDOW, params=PARAMS)
    closed = pf.trades[pf.trades["exit_event"] == "exit"]
    median_hold = float(closed["bars_held"].median())
    assert 5 <= median_hold <= 35, f"median hold {median_hold} bars is off the half-life scale"


def test_results_are_reproducible_across_cost_assumptions(prices):
    """Sensitivity, computed. Doubling every cost input roughly doubles the drag and the strategy
    survives it here — which is only worth saying because the number is small to begin with."""
    live_mask = None
    nets = {}
    for label, model in [
        ("base", CostModel()),
        ("double", CostModel(commission_bps=1.0, half_spread_bps=4.0)),
        ("quadruple", CostModel(commission_bps=2.0, half_spread_bps=8.0)),
    ]:
        pf = backtest_portfolio(prices, PAIRS, window=WINDOW, params=PARAMS, costs=model)
        live_mask = pf.weights.sum(axis=1) > 0
        nets[label] = _annualised_sharpe(pf.net_returns[live_mask])
    assert nets["base"] > nets["double"] > nets["quadruple"]
    assert nets["quadruple"] > 0.9, "the edge here is not a cost-model artefact at 4x costs"
    assert live_mask is not None
