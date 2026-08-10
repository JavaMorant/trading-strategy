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
    # THE number: two legs, in and out. 10 bps of gross notional per completed pair trade.
    assert c.pair_round_trip_bps == 10.0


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
