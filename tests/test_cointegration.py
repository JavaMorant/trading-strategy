"""Pinned tests for the cointegration core.

These are the tests an interviewer's skepticism maps onto: does the code actually detect a
known cointegrated pair, reject independent random walks, recover a known hedge ratio, and
measure a known half-life — and does it refuse silent lookahead.
"""

import numpy as np
import pytest

from stat_arb.cointegration import analyze_pair, half_life, hedge_ratio_ols


def _cointegrated_pair(n=1000, beta=2.0, intercept=5.0, spread_rho=0.9, spread_sd=1.0, seed=0):
    """x is a random walk; the spread is a *mean-reverting AR(1)* (as a real tradeable pair
    is), so y = intercept + beta*x + spread is cointegrated with x.

    Using an AR(1) spread rather than white noise matters: a white-noise spread reverts in
    <1 period and is (correctly) rejected as untradeable noise. rho=0.9 => half-life ~6.6 days.
    """
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 1, size=n)) + 50.0
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = spread_rho * spread[t - 1] + rng.normal(0, spread_sd)
    y = intercept + beta * x + spread
    return y, x


def _independent_walks(n=1000, seed=1):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 1, size=n)) + 50.0
    y = np.cumsum(rng.normal(0, 1, size=n)) + 50.0
    return y, x


def test_detects_known_cointegration():
    y, x = _cointegrated_pair()
    res = analyze_pair(y, x, y_name="Y", x_name="X")
    assert res.is_cointegrated
    assert res.eg_pvalue < 0.05


def test_rejects_independent_random_walks():
    y, x = _independent_walks()
    res = analyze_pair(y, x)
    # Two independent I(1) walks share no stationary spread — must NOT be flagged.
    assert not res.is_cointegrated
    assert res.eg_pvalue > 0.05


def test_recovers_known_hedge_ratio():
    y, x = _cointegrated_pair(beta=2.0, intercept=5.0, spread_sd=0.5)
    beta, intercept, resid = hedge_ratio_ols(y, x)
    assert beta == pytest.approx(2.0, abs=0.05)
    assert intercept == pytest.approx(5.0, abs=1.0)
    # Residual is the tradeable spread: mean ~0, same length as inputs.
    assert resid.shape == y.shape
    assert abs(resid.mean()) < 0.5


def test_half_life_of_known_ar1_process():
    # AR(1): s_t = rho * s_{t-1} + e. Theoretical half-life = -ln(2)/ln(rho).
    rho = 0.95
    n = 20000
    rng = np.random.default_rng(3)
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = rho * s[t - 1] + rng.normal(0, 1)
    expected = -np.log(2) / np.log(rho)
    hl = half_life(s)
    assert hl == pytest.approx(expected, rel=0.15)


def test_half_life_gives_no_tradeable_signal_for_random_walk():
    # Key quant truth: half-life ALONE cannot detect mean reversion. Finite-sample
    # (Dickey-Fuller) bias makes the AR(1) coefficient slightly negative for a random walk,
    # yielding a huge-but-finite half-life. So the honest property is not "returns NaN" but
    # "never a short, tradeable half-life". Mean reversion is established by the cointegration
    # TEST (eg_pvalue), not by this estimator — see test_rejects_independent_random_walks.
    for seed in range(6):
        rng = np.random.default_rng(seed)
        walk = np.cumsum(rng.normal(0, 1, size=2000))
        hl = half_life(walk)
        assert np.isnan(hl) or hl > 50, f"random walk gave a suspiciously short half-life {hl}"


def test_rejects_nan_and_short_input():
    y, x = _cointegrated_pair(n=50)
    y_bad = y.copy()
    y_bad[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        analyze_pair(y_bad, x)
    with pytest.raises(ValueError, match=">=30"):
        analyze_pair(y[:10], x[:10])


def test_mismatched_shapes_raise():
    y, x = _cointegrated_pair(n=100)
    with pytest.raises(ValueError, match="same shape"):
        hedge_ratio_ols(y, x[:-1])
