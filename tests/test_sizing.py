"""Pinned tests for fractional-Kelly sizing.

The Kelly maths is checkable by hand, so it is checked by hand here — including the two claims
the module docstring makes out loud (half Kelly keeps 75% of the growth; double Kelly gives
zero growth), because a comment asserting a formula is not evidence that the code implements it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stat_arb.sizing import (
    KellyParams,
    fractional_kelly,
    growth_rate,
    kelly_fraction,
    rolling_fractional_kelly,
)


def _returns(mu: float, sigma: float, n: int = 2000, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-01", periods=n, name="Date")
    return pd.Series(rng.normal(mu, sigma, size=n), index=idx)


def test_kelly_fraction_is_mu_over_variance():
    # Hand-worked: mean 0.001/day, sd 0.01/day => f* = 0.001 / 0.0001 = 10x leverage.
    # Ten times levered on a single pair — honest, and exactly why the cap exists.
    r = pd.Series([0.001] * 5 + [0.011, -0.009] * 50)
    expected = float(np.mean(r) / np.var(r, ddof=1))
    assert kelly_fraction(r) == pytest.approx(expected, rel=1e-12)


def test_kelly_estimates_are_wildly_noisy_even_with_eighty_years_of_data():
    """The single best argument for fractional Kelly, pinned as a fact instead of a slogan.

    Draw from a process whose TRUE Kelly fraction is exactly 5.0, using 20,000 daily returns —
    eighty years of data, far more than anyone has. The estimates are unbiased and still scatter
    by ~15% one standard error, because f* = mu/sigma^2 inherits all of mu's estimation error:
    s.e.(f_hat) ~= 1 / (sigma * sqrt(n)) = 0.71 here. Bet the point estimate at full Kelly and
    you are routinely 20% over-levered on the best data you will ever have.
    """
    truth = 0.0005 / 0.0001
    estimates = np.array([kelly_fraction(_returns(0.0005, 0.01, 20000, seed=s)) for s in range(20)])
    assert estimates.mean() == pytest.approx(truth, rel=0.10), "estimator should be ~unbiased"
    assert 0.4 < estimates.std(ddof=1) < 1.2, "dispersion should match s.e. ~ 1/(sigma*sqrt(n))"
    worst = np.abs(estimates - truth).max() / truth
    assert worst > 0.15, f"worst mis-estimate was only {worst:.0%} — the point stands or it doesn't"


def test_full_kelly_maximises_growth_and_double_kelly_gives_none():
    """The two sentences the module claims, verified numerically rather than asserted:
    growth peaks exactly at f* = mu/var, and g(2*f*) = 0 — bet twice Kelly and the long-run
    growth rate of your capital is ZERO, before you have made a single estimation error."""
    mu, var = 0.0008, 0.0001
    f_star = mu / var
    grid = np.linspace(0.0, 2.5 * f_star, 2001)
    growth = [growth_rate(f, mu, var) for f in grid]
    assert grid[int(np.argmax(growth))] == pytest.approx(f_star, rel=0.01)
    assert growth_rate(f_star, mu, var) == pytest.approx(mu**2 / (2 * var), rel=1e-12)
    assert growth_rate(2 * f_star, mu, var) == pytest.approx(0.0, abs=1e-15)


def test_half_kelly_keeps_three_quarters_of_the_growth():
    """The number to quote when asked why fractional Kelly: g(c*f*) / g(f*) = 2c - c^2.
    Half Kelly => 75% of the growth for HALF the volatility. Quarter Kelly => ~44% for a
    quarter of it. That asymmetry is the whole argument."""
    mu, var = 0.0006, 0.0001
    f_star = mu / var
    best = growth_rate(f_star, mu, var)
    for c, expected in [(0.5, 0.75), (0.25, 0.4375), (1.0, 1.0)]:
        assert growth_rate(c * f_star, mu, var) / best == pytest.approx(expected, rel=1e-12)


def test_full_kelly_volatility_equals_the_sharpe_ratio():
    """The sentence that ends most Kelly arguments: at full Kelly, strategy volatility = the
    strategy's Sharpe ratio. A Sharpe-1 strategy run at full Kelly is a 100%-vol product."""
    mu, sigma = 0.0004, 0.008
    sharpe = mu / sigma
    f_star = mu / sigma**2
    assert f_star * sigma == pytest.approx(sharpe, rel=1e-12)


def test_negative_edge_sizes_to_zero_not_to_a_reversed_bet():
    losing = _returns(mu=-0.0005, sigma=0.01, n=1000, seed=2)
    assert kelly_fraction(losing) < 0  # the raw estimate is honest about the sign...
    assert fractional_kelly(losing) == 0.0  # ...and the tradeable size refuses to invert it


def test_cap_binds_before_kelly_does():
    strong = _returns(mu=0.002, sigma=0.01, n=1000, seed=3)
    raw = kelly_fraction(strong)
    assert raw > 10, "this fixture is meant to produce an absurd, uninvestable Kelly"
    params = KellyParams(fraction=0.25, max_leverage=1.0)
    assert fractional_kelly(strong, params) == 1.0
    # Raise the cap and the fraction becomes the binding constraint instead.
    assert fractional_kelly(strong, KellyParams(fraction=0.25, max_leverage=50.0)) == pytest.approx(
        0.25 * raw, rel=1e-12
    )


def test_no_estimate_is_not_an_estimate_of_zero():
    short = pd.Series([0.01, -0.01, 0.02])
    assert np.isnan(kelly_fraction(short, min_periods=30))  # NaN: "no estimate"
    assert fractional_kelly(short) == 0.0  # ...which the tradeable size turns into "don't trade"
    flat = pd.Series([0.0] * 500)
    assert np.isnan(kelly_fraction(flat)), "zero variance must not divide by zero"


def test_rolling_kelly_matches_the_loop_it_replaces():
    """Vectorised is where off-by-one lookahead hides, so the rolling estimate is pinned
    against an explicit loop that can only see [t-lookback, t-1]."""
    r = _returns(mu=0.0004, sigma=0.01, n=600, seed=4)
    params = KellyParams(fraction=0.25, max_leverage=5.0, lookback=100, min_periods=100)
    rolled = rolling_fractional_kelly(r, params)
    for t in (100, 250, 599):
        window = r.iloc[max(0, t - params.lookback) : t]
        assert rolled.iloc[t] == pytest.approx(fractional_kelly(window, params), rel=1e-10)


def test_rolling_kelly_cannot_see_the_bar_it_sizes():
    r = _returns(mu=0.0004, sigma=0.01, n=500, seed=5)
    params = KellyParams(lookback=100, min_periods=100, max_leverage=5.0)
    base = rolling_fractional_kelly(r, params)
    mutated = r.copy()
    mutated.iloc[300:] += 0.05  # a huge fake edge in "the future"
    after = rolling_fractional_kelly(mutated, params)
    pd.testing.assert_series_equal(base.iloc[:300], after.iloc[:300])
    assert after.iloc[301:].sum() > base.iloc[301:].sum(), "the mutation must actually bite"
    # Warm-up produces no size rather than a size from three data points.
    assert (base.iloc[: params.min_periods] == 0.0).all()


def test_params_validate():
    with pytest.raises(ValueError, match="fraction"):
        KellyParams(fraction=0.0)
    with pytest.raises(ValueError, match="fraction"):
        KellyParams(fraction=1.5)  # "fractional" Kelly above 1.0 is over-betting, not sizing
    with pytest.raises(ValueError, match="max_leverage"):
        KellyParams(max_leverage=0.0)
    with pytest.raises(ValueError, match="lookback"):
        KellyParams(lookback=10)
    with pytest.raises(ValueError, match="min_periods"):
        KellyParams(lookback=100, min_periods=200)
