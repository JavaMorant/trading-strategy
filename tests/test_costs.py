"""Pinned tests for the cost model.

Small module, but it is the one an interviewer converts straight into a number: "so what does
a round trip cost you?" These tests pin that answer so the docstring and the arithmetic cannot
drift apart.
"""

from __future__ import annotations

import pandas as pd
import pytest

from stat_arb.costs import ZERO_COSTS, CostModel


def test_default_costs_are_the_documented_numbers():
    c = CostModel()
    assert (c.commission_bps, c.half_spread_bps) == (0.5, 2.0)
    assert c.per_side_bps == 2.5  # one leg, one direction
    assert c.round_trip_bps == 5.0  # one leg, in and out
    # THE number: two legs, in and out, per unit of GROSS notional. 2x per-side, not 4x — the
    # engine normalises the legs to |w_y| + |w_x| = 1, so the two entry fills move 1 unit of
    # gross between them and the two exit fills move 1 more. See the test below.
    assert c.pair_round_trip_bps == 5.0


def test_pair_round_trip_matches_what_the_engine_actually_charges(prices):
    """The headline cost number, reconciled against the engine rather than against a fill count.

    "Four fills, so four times the per-side cost" is the plausible-sounding version and it is
    wrong by 2x: `backtest.py` sizes the legs so |w_y| + |w_x| = 1, so entering a pair consumes
    ONE unit of gross turnover and exiting consumes one more. Two units at `per_side_bps` is the
    bill, and this test measures it on real prices so the docstring cannot drift away from it.
    """
    from stat_arb.backtest import backtest_pair

    res = backtest_pair(prices, "CVX", "XOM", window=252)
    trade = res.trades.iloc[0]
    i0 = res.turnover.index.get_loc(trade["entry_date"])
    i1 = res.turnover.index.get_loc(trade["exit_date"])

    assert float(res.exposure.iloc[i0].abs().sum()) == pytest.approx(1.0), "unit size = 1x gross"
    # Entry and exit each move one unit of gross; the small excess is beta drifting mid-trade.
    round_trip_turnover = float(res.turnover.iloc[i0 : i1 + 2].sum())
    assert round_trip_turnover == pytest.approx(2.0, abs=0.15)

    model = CostModel()
    charged_bps = round_trip_turnover * model.per_side_bps
    assert charged_bps == pytest.approx(model.pair_round_trip_bps, abs=0.4)
    assert model.pair_round_trip_bps == 5.0
    assert charged_bps < 8.0, "if this ever approaches 10 bps the quoted figure is the 4x error"


def test_cost_is_linear_in_turnover_and_charged_per_unit_traded():
    c = CostModel(commission_bps=1.0, half_spread_bps=3.0)  # 4 bps per side
    assert c.on_turnover(1.0) == pytest.approx(4e-4)
    assert c.on_turnover(0.0) == 0.0
    assert c.on_turnover(2.0) == pytest.approx(2 * c.on_turnover(1.0))
    turnover = pd.Series([0.0, 1.0, 0.5, 2.0])
    pd.testing.assert_series_equal(c.on_turnover(turnover), turnover * 4e-4)


def test_zero_cost_model_is_free_and_exists_only_for_the_gross_book():
    assert ZERO_COSTS.per_side_bps == 0.0
    assert ZERO_COSTS.on_turnover(1_000.0) == 0.0


def test_negative_costs_are_refused():
    # A negative cost is a rebate, and a rebate model that silently turns turnover into profit
    # is how a backtest starts paying you to trade.
    with pytest.raises(ValueError, match="negative"):
        CostModel(commission_bps=-0.1)
    with pytest.raises(ValueError, match="negative"):
        CostModel(half_spread_bps=-1.0)


def test_doubling_the_cost_assumptions_doubles_the_bill():
    """The sensitivity answer has to be computable, not rhetorical: this is the exact operation
    the '"what if costs are double?"' response performs."""
    base = CostModel()
    doubled = CostModel(commission_bps=1.0, half_spread_bps=4.0)
    assert doubled.on_turnover(3.0) == pytest.approx(2 * base.on_turnover(3.0))
