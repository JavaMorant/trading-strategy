"""Pinned tests for the backtest engine.

Three things have to be true before any number this engine produces is worth saying out loud:

  1. **Costs strictly reduce returns.** Not "usually", not "on average" — every bar, and the
     total strictly. A backtest where costs can help has a sign error somewhere.
  2. **It is deterministic.** The same fixture in gives byte-identical returns and trades out,
     or "reproducible" is a word rather than a property.
  3. **It cannot see the future.** Rewriting the price history AFTER bar k must not move a
     single return before it.

Everything else here is arithmetic that should reconcile by hand, and does.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stat_arb.backtest import backtest_pair, backtest_portfolio, kelly_sized_pair
from stat_arb.costs import ZERO_COSTS, CostModel
from stat_arb.signals import SignalParams
from stat_arb.sizing import KellyParams

PAIR = ("CVX", "XOM")
PAIRS = [("CVX", "XOM"), ("CSX", "UNP"), ("KO", "PEP")]


def _run(prices, **kwargs):
    kwargs.setdefault("window", 252)
    return backtest_pair(prices, *PAIR, **kwargs)


# --------------------------------------------------------------------------------------
# 1. Costs strictly reduce returns
# --------------------------------------------------------------------------------------


def test_costs_strictly_reduce_gross_returns(prices):
    free = _run(prices, costs=ZERO_COSTS)
    paid = _run(prices, costs=CostModel())

    # The cost model must change ONLY the bill, never the trading. If the positions differ,
    # the gross/net comparison is between two different strategies and proves nothing.
    pd.testing.assert_frame_equal(free.exposure, paid.exposure)
    pd.testing.assert_series_equal(free.gross_returns, paid.gross_returns)

    assert (free.costs == 0.0).all(), "the zero-cost model must be exactly free"
    pd.testing.assert_series_equal(free.net_returns, free.gross_returns, check_names=False)

    assert (paid.costs >= 0.0).all(), "a negative cost is a rebate, and this is not that model"
    assert paid.costs.sum() > 0.0, "a fixture that never trades cannot prove anything about costs"
    assert (paid.net_returns <= paid.gross_returns).all(), "costs must never help, on any bar"
    assert paid.net_returns.sum() < paid.gross_returns.sum()
    # Exact identity, not an approximation: net is gross minus the bill, nothing else.
    pd.testing.assert_series_equal(
        paid.net_returns, paid.gross_returns - paid.costs, check_names=False
    )


def test_higher_cost_assumptions_monotonically_reduce_net_returns(prices):
    """The cost-sensitivity answer, computed rather than asserted: this is the curve to quote
    when asked 'what if your costs are wrong?'"""
    totals = [
        _run(prices, costs=CostModel(commission_bps=0.5 * m, half_spread_bps=2.0 * m))
        .net_returns.sum()
        for m in (0, 1, 2, 4, 8)
    ]
    assert totals == sorted(totals, reverse=True), f"net return must fall as costs rise: {totals}"
    assert totals[0] > totals[-1]


def test_more_trading_costs_more(prices):
    lazy = _run(prices, params=SignalParams(z_entry=3.0, z_exit=0.25))
    busy = _run(prices, params=SignalParams(z_entry=1.0, z_exit=0.25))
    assert busy.turnover.sum() > lazy.turnover.sum()
    assert busy.costs.sum() > lazy.costs.sum()


def test_the_open_position_is_liquidated_at_the_end(prices):
    """A backtest that ends holding a position books its unrealised mark for free unless the
    exit is charged. The fixture ends mid-trade, so this is a live case, not a hypothetical."""
    closed = _run(prices, final_liquidation=True)
    left_open = _run(prices, final_liquidation=False)
    assert float(closed.exposure.iloc[-1].abs().sum()) > 0, "fixture must end holding something"
    assert closed.costs.iloc[-1] > left_open.costs.iloc[-1]
    assert closed.net_returns.sum() < left_open.net_returns.sum()


# --------------------------------------------------------------------------------------
# 2. Determinism
# --------------------------------------------------------------------------------------


def test_backtest_is_deterministic_on_the_fixture(prices):
    a, b = _run(prices), _run(prices)
    pd.testing.assert_series_equal(a.gross_returns, b.gross_returns)
    pd.testing.assert_series_equal(a.net_returns, b.net_returns)
    pd.testing.assert_series_equal(a.costs, b.costs)
    pd.testing.assert_frame_equal(a.exposure, b.exposure)
    pd.testing.assert_frame_equal(a.trades, b.trades)
    # Bit-identical, not merely close: nothing in this engine may be random or order-dependent.
    assert a.net_returns.to_numpy().tobytes() == b.net_returns.to_numpy().tobytes()


def test_portfolio_is_deterministic_on_the_fixture(prices):
    a = backtest_portfolio(prices, PAIRS, window=252)
    b = backtest_portfolio(prices, PAIRS, window=252)
    pd.testing.assert_series_equal(a.net_returns, b.net_returns)
    pd.testing.assert_frame_equal(a.weights, b.weights)
    pd.testing.assert_frame_equal(a.trades, b.trades)
    # Pair ORDER must not change the book either — a portfolio that depends on the order its
    # pairs were listed in is not a portfolio.
    reordered = backtest_portfolio(prices, list(reversed(PAIRS)), window=252)
    pd.testing.assert_series_equal(a.net_returns, reordered.net_returns)


# --------------------------------------------------------------------------------------
# 3. No lookahead
# --------------------------------------------------------------------------------------


def test_future_prices_cannot_change_past_pnl(prices):
    k = 600
    mutated = prices.copy()
    mutated.iloc[k + 1 :, :] *= 2.5  # the whole panel doubles-and-a-half after bar k

    base, after = _run(prices), _run(mutated)
    for attr in ("gross_returns", "net_returns", "costs", "turnover"):
        pd.testing.assert_series_equal(
            getattr(base, attr).iloc[: k + 1], getattr(after, attr).iloc[: k + 1]
        )
    pd.testing.assert_frame_equal(base.exposure.iloc[: k + 1], after.exposure.iloc[: k + 1])
    # Trades that closed before the mutation must be untouched, field for field.
    cutoff = prices.index[k]
    old_base = base.trades[base.trades["exit_date"] < cutoff].reset_index(drop=True)
    old_after = after.trades[after.trades["exit_date"] < cutoff].reset_index(drop=True)
    assert len(old_base) >= 3, "need real closed trades before the cutoff for this to mean anything"
    pd.testing.assert_frame_equal(old_base, old_after)
    # ...and the mutation genuinely bites afterwards, so none of the above is vacuous.
    assert not np.allclose(
        base.gross_returns.iloc[k + 1 :], after.gross_returns.iloc[k + 1 :]
    )


def test_the_execution_lag_is_load_bearing(prices):
    """`lag=0` — deciding from tonight's close and being credited with the move INTO that close
    — is the classic silent lookahead. Here it turns +6.9% into -4.3%.

    The direction is the part worth remembering: for a CONTRARIAN signal, same-bar execution
    back-tests *worse*, because the position is credited with the very move that triggered it.
    On a momentum signal the identical bug back-tests *better*. So "my numbers look plausible"
    is no evidence at all that the lag is right — only the shift is.
    """
    lagged = _run(prices, lag=1)
    same_bar = _run(prices, lag=0)
    assert lagged.gross_returns.sum() > 0.05
    assert same_bar.gross_returns.sum() < -0.02
    assert abs(lagged.gross_returns.sum() - same_bar.gross_returns.sum()) > 0.10


def test_position_held_on_a_bar_was_decided_on_the_previous_one(prices):
    res = _run(prices, lag=1)
    sig = res.signals
    held_direction = np.sign(res.exposure[PAIR[0]]).astype(np.int8)
    expected = sig["target"].shift(1).fillna(0).astype(np.int8)
    pd.testing.assert_series_equal(held_direction, expected, check_names=False)


# --------------------------------------------------------------------------------------
# Construction: neutrality, exposure, ledger reconciliation
# --------------------------------------------------------------------------------------


def test_gross_exposure_is_the_size_and_the_legs_face_opposite_ways(prices):
    res = _run(prices)
    gross = res.exposure.abs().sum(axis=1)
    assert gross.max() == pytest.approx(1.0), "unit size must mean exactly 1x gross"
    active = res.exposure[gross > 0]
    # One leg long, one short, always — that is what makes it a spread rather than a punt.
    assert (np.sign(active[PAIR[0]]) == -np.sign(active[PAIR[1]])).all()


def test_hedge_ratio_neutral_is_not_dollar_neutral_and_the_gap_is_real(prices):
    """The claim being defended is 'market-neutral', which means neutral to the factor the
    regression identified — legs sized (1, -beta). That is NOT equal dollars per leg unless
    beta = 1. On real XOM/CVX the residual net dollar exposure runs to ~0.6 of gross, and
    pretending otherwise would be the false half of a 'dollar-neutral' claim.
    """
    res = _run(prices)
    net_dollar = res.exposure.sum(axis=1)
    assert net_dollar.abs().max() > 0.2, "a beta far from 1 must leave visible net exposure"
    # It is bounded by gross exposure and signed both ways — a residual, not a directional bet.
    assert net_dollar.abs().max() <= res.exposure.abs().sum(axis=1).max() + 1e-12
    assert net_dollar.min() < 0 < net_dollar.max()


def test_trade_ledger_reconciles_with_the_return_series(prices):
    """Every dollar in the ledger must be a dollar in the return series. If a bar's P&L or cost
    belongs to no trade (or to two), the per-trade statistics quietly disagree with the headline.
    """
    res = _run(prices)
    assert len(res.trades) > 0
    assert res.trades["gross_return"].sum() == pytest.approx(res.gross_returns.sum(), abs=1e-12)
    assert res.trades["cost"].sum() == pytest.approx(res.costs.sum(), abs=1e-12)
    assert res.trades["net_return"].sum() == pytest.approx(res.net_returns.sum(), abs=1e-12)
    assert (res.trades["bars_held"] > 0).all()
    assert set(res.trades["direction"]) <= {-1, 1}
    assert set(res.trades["exit_event"]) <= {
        "exit", "stop", "time_stop", "flat_no_signal", "size_floor", "end_of_sample"
    }
    assert "" not in set(res.trades["exit_event"]), "every closed trade must say why it ended"
    # Entry z must be beyond the entry threshold, by construction of the state machine.
    assert (res.trades["entry_z"].abs() >= 2.0).all()


def test_trade_from_cannot_inherit_a_position_decided_before_the_block_opened(prices):
    """The no-selection-lookahead invariant, tested at the bar where it actually breaks.

    `trade_from` must mask the DECIDED exposure, not the held one. Masking `held` leaves the bar
    AT `trade_from` holding `decided[t0 - 1]` — a position decided on the last bar of the
    formation window, before the pair had been selected. That off-by-one shipped: 4 of the 20
    blocks in the real run opened already in a position, while `test_walkforward.py`'s
    block-opens-flat test passed, because the 6-ticker fixture never lands a decision on a block
    boundary. So the case is CONSTRUCTED here rather than waited for.
    """
    base = _run(prices)
    decided = base.signals["target"]
    # Bars whose PREVIOUS bar already decided a position — exactly the case that must be masked.
    prior = decided.shift(1).fillna(0)
    candidates = decided.index[(prior != 0) & (decided.index > decided.index[300])]
    assert len(candidates) > 0, "fixture must contain the case or this test proves nothing"
    open_bar = candidates[0]

    # Non-vacuous: without the mask, this bar really is holding something inherited.
    assert float(base.exposure.loc[open_bar].abs().sum()) > 0

    res = _run(prices, trade_from=open_bar)
    assert float(res.exposure.loc[open_bar].abs().sum()) == 0.0, "block opened already in a trade"
    assert float(res.gross_returns.loc[open_bar]) == 0.0
    assert float(res.turnover.loc[open_bar]) == 0.0, "an inherited mark shows up as entry turnover"
    assert (res.exposure.loc[:open_bar] == 0.0).to_numpy().all()
    # ...and the mask switches off the past, not the whole book.
    assert float(res.exposure.abs().to_numpy().sum()) > 0.0


def test_a_position_closed_by_the_kelly_size_floor_says_so_in_the_ledger(prices):
    """41% of the shipped run's trades ended because `rolling_fractional_kelly` returned 0.0 —
    a negative trailing edge floored at zero — while the signal still wanted the position on.
    The state machine recorded a quiet bar, so those rows carried `exit_event == ''`, which is
    documented as meaning "nothing happened". A blank there is not a missing label: it silently
    attributes a SIZING decision to the signal in every hold-time and hit-rate statistic.
    """
    res = kelly_sized_pair(prices, *PAIR, kelly=KellyParams(), window=252)
    events = res.trades["exit_event"].value_counts().to_dict()
    assert "" not in events, f"a trade ended for no recorded reason: {events}"
    assert events.get("size_floor", 0) > 0, "fixture must exercise the size floor"

    # Every size_floor row must be a real one: signal still on, size gone to zero.
    sized = res.signals["target"].shift(1).fillna(0)
    for _, trade in res.trades[res.trades["exit_event"] == "size_floor"].iterrows():
        close_bar = res.exposure.index[res.exposure.index.get_loc(trade["exit_date"]) + 1]
        assert sized.loc[close_bar] != 0, "signal was flat, so this was not the size floor"
        assert float(res.exposure.loc[close_bar].abs().sum()) == 0.0

    # At unit size the floor cannot fire, so the label must never appear there.
    unit = _run(prices)
    assert "size_floor" not in set(unit.trades["exit_event"])


def test_a_pair_that_never_signals_produces_a_flat_empty_book(prices):
    res = _run(prices, params=SignalParams(z_entry=99.0, z_exit=0.5, z_stop=100.0))
    assert len(res.trades) == 0
    assert (res.exposure == 0.0).to_numpy().all()
    assert res.gross_returns.abs().sum() == 0.0
    assert res.costs.sum() == 0.0, "no trades must cost exactly nothing"


# --------------------------------------------------------------------------------------
# Sizing wired in
# --------------------------------------------------------------------------------------


def test_kelly_sizing_respects_the_leverage_cap_and_never_inverts_a_signal(prices):
    kelly = KellyParams(fraction=0.25, max_leverage=0.5, lookback=252, min_periods=126)
    res = kelly_sized_pair(prices, *PAIR, kelly=kelly, window=252)
    gross = res.exposure.abs().sum(axis=1)
    assert gross.max() <= 0.5 + 1e-12, "the cap must bind"
    assert gross.max() > 0.0, "...but not to zero, or the test proves nothing"
    # Sizing scales a position; it must never flip one. Compare directions against unit size.
    unit = backtest_pair(prices, *PAIR, window=252)
    sized_dir = np.sign(res.exposure[PAIR[0]])
    unit_dir = np.sign(unit.exposure[PAIR[0]])
    assert ((sized_dir == unit_dir) | (sized_dir == 0)).all()


def test_kelly_sizing_uses_only_past_returns(prices):
    kelly = KellyParams(fraction=0.25, max_leverage=1.0, lookback=252, min_periods=126)
    k = 600
    mutated = prices.copy()
    mutated.iloc[k + 1 :, :] *= 2.5
    base = kelly_sized_pair(prices, *PAIR, kelly=kelly, window=252)
    after = kelly_sized_pair(mutated, *PAIR, kelly=kelly, window=252)
    pd.testing.assert_frame_equal(base.exposure.iloc[: k + 1], after.exposure.iloc[: k + 1])


def test_kelly_sized_pair_refuses_a_manual_size(prices):
    with pytest.raises(TypeError, match="computes `size` itself"):
        kelly_sized_pair(prices, *PAIR, window=252, size=2.0)


def test_negative_size_is_refused(prices):
    with pytest.raises(ValueError, match="size must be >= 0"):
        _run(prices, size=-1.0)


# --------------------------------------------------------------------------------------
# Portfolio
# --------------------------------------------------------------------------------------


def test_portfolio_weights_are_a_normalised_ex_ante_risk_budget(prices):
    pf = backtest_portfolio(prices, PAIRS, window=252)
    totals = pf.weights.sum(axis=1)
    live = totals > 0
    assert live.sum() > 300, "the fixture must have a live book for most of its length"
    assert np.allclose(totals[live], 1.0), "an active book must be fully allocated, never levered"
    assert (pf.weights >= 0).to_numpy().all(), "a negative pair weight would short the strategy"
    # Warm-up allocates nothing rather than guessing — no risk estimate, no capital.
    assert totals.iloc[0] == 0.0


def test_portfolio_never_holds_a_position_at_zero_weight(prices):
    """The bug this test exists for: weighting by realised P&L volatility gives a pair that has
    been flat all window a measured vol of exactly zero, so it receives no capital on the very
    bar it finally signals. Weighting by the pair's unit-exposure SPREAD return — the risk of
    the position, not of the timing — removes the deadlock. Warm-up rows are exempt because no
    pair has an estimate yet.
    """
    pf = backtest_portfolio(prices, PAIRS, window=252)
    warm = pf.weights.sum(axis=1) > 0
    for label, res in pf.pairs.items():
        holding = res.exposure.iloc[:, 0] != 0
        starved = holding & warm & (pf.weights[label] == 0.0)
        assert starved.sum() == 0, f"{label} held a position at zero weight on {starved.sum()} bars"


def test_portfolio_costs_strictly_reduce_the_book(prices):
    free = backtest_portfolio(prices, PAIRS, window=252, costs=ZERO_COSTS)
    paid = backtest_portfolio(prices, PAIRS, window=252, costs=CostModel())
    # Same weights in both books, so this compares one portfolio with and without its bill.
    pd.testing.assert_frame_equal(free.weights, paid.weights)
    pd.testing.assert_series_equal(free.gross_returns, paid.gross_returns)
    assert (paid.costs >= 0).all()
    assert paid.costs.sum() > 0
    assert (paid.net_returns <= paid.gross_returns).all()
    assert paid.net_returns.sum() < paid.gross_returns.sum()
    pd.testing.assert_series_equal(
        paid.net_returns, paid.gross_returns - paid.costs, check_names=False
    )


def test_portfolio_turnover_reconciles_exactly_to_the_portfolio_cost(prices):
    """Turnover and cost are the same quantity times a constant, and the weighting must not
    break that. A reported turnover figure that does not reproduce the reported cost figure is
    one of the two that is wrong, and there is no way to tell which from the outside."""
    model = CostModel()
    pf = backtest_portfolio(prices, PAIRS, window=252, costs=model)
    pd.testing.assert_series_equal(
        pf.costs, pf.turnover * (model.per_side_bps / 1e4), check_names=False
    )
    assert (pf.turnover >= 0).all(), "turnover is gross notional; it cannot be negative"
    assert pf.turnover.sum() > 0


def test_portfolio_diversifies_rather_than_just_averaging(prices):
    """Sanity that combining pairs is doing something: the portfolio's volatility must be below
    the average of its constituents' (imperfect correlation), or the equal-risk layer is inert.
    """
    pf = backtest_portfolio(prices, PAIRS, window=252)
    live = pf.weights.sum(axis=1) > 0
    port_vol = float(pf.gross_returns[live].std())
    mean_pair_vol = float(
        np.mean([res.gross_returns[live].std() for res in pf.pairs.values()])
    )
    assert 0 < port_vol < mean_pair_vol


def test_portfolio_rejects_empty_and_duplicate_pair_lists(prices):
    with pytest.raises(ValueError, match="no pairs"):
        backtest_portfolio(prices, [], window=252)
    with pytest.raises(ValueError, match="duplicate pair"):
        backtest_portfolio(prices, [PAIR, PAIR], window=252)


def test_unknown_leg_and_self_pair_raise(prices):
    with pytest.raises(KeyError, match="NOPE"):
        backtest_pair(prices, "NOPE", "XOM", window=252)
    with pytest.raises(ValueError, match="two different legs"):
        backtest_pair(prices, "XOM", "XOM", window=252)
