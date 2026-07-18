"""Pinned tests for the cointegration core.

These are the tests an interviewer's skepticism maps onto: does the code actually detect a
known cointegrated pair, reject independent random walks (at the right rate), recover a known
hedge ratio and half-life, require both legs to be I(1), and use ONLY the window it is handed
(no lookahead)?
"""

import numpy as np
import pytest

from stat_arb.cointegration import (
    analyze_both_directions,
    analyze_pair,
    half_life,
    hedge_ratio_ols,
    is_i1,
)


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


def _independent_walk(n=1000, seed=1):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(0, 1, size=n)) + 50.0


def test_detects_known_cointegration():
    y, x = _cointegrated_pair()
    res = analyze_pair(y, x, y_name="Y", x_name="X")
    assert res.is_cointegrated
    assert res.eg_pvalue < 0.05
    assert res.y_is_i1 and res.x_is_i1


def test_rejects_independent_random_walks_at_expected_rate():
    # Under the null (no cointegration) the EG test rejects ~alpha of the time BY DESIGN, so a
    # single seed is a coin flip, not a property. Pin the RATE across many independent draws.
    n_trials = 25
    eg_rejections = 0
    coint_flags = 0
    for seed in range(n_trials):
        y = _independent_walk(n=800, seed=100 + seed)
        x = _independent_walk(n=800, seed=500 + seed)
        res = analyze_pair(y, x)
        eg_rejections += res.eg_pvalue < 0.05
        coint_flags += res.is_cointegrated
    # Expected EG false-positive count ~1.25 at alpha=0.05; <=5 is a safe upper bound.
    assert eg_rejections <= 5, f"EG rejected {eg_rejections}/{n_trials} random-walk pairs"
    # With the half-life + I(1) gates on top, near-zero should survive as "cointegrated".
    assert coint_flags <= 2, f"{coint_flags}/{n_trials} random-walk pairs wrongly flagged"


def test_recovers_known_hedge_ratio():
    y, x = _cointegrated_pair(beta=2.0, intercept=5.0, spread_sd=0.5)
    beta, intercept, resid = hedge_ratio_ols(y, x)
    assert beta == pytest.approx(2.0, abs=0.05)
    assert intercept == pytest.approx(5.0, abs=1.0)
    assert resid.shape == y.shape
    # Load-bearing: the recovered spread is actually mean-reverting (finite half-life),
    # not merely mean-zero (which OLS guarantees trivially).
    assert np.isfinite(half_life(resid))


def test_half_life_of_known_ar1_process():
    # AR(1): s_t = rho*s_{t-1} + e  =>  Δs_t = (rho-1)*s_{t-1} + e, so b_true = rho-1.
    # The code computes -ln(2)/b, so the matching expected value is -ln(2)/(rho-1).
    rho = 0.95
    n = 20000
    rng = np.random.default_rng(3)
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = rho * s[t - 1] + rng.normal(0, 1)
    expected = -np.log(2) / (rho - 1)
    hl = half_life(s)
    assert hl == pytest.approx(expected, rel=0.10)


def test_half_life_gives_no_tradeable_signal_for_random_walk():
    # Key quant truth: half-life ALONE cannot detect mean reversion. Finite-sample
    # (Dickey-Fuller) bias makes b̂ slightly negative for a random walk, yielding a
    # huge-but-finite half-life. The honest property is not "returns NaN" but "never a short,
    # tradeable half-life". Mean reversion is established by the cointegration TEST, not here.
    for seed in range(6):
        rng = np.random.default_rng(seed)
        walk = np.cumsum(rng.normal(0, 1, size=2000))
        hl = half_life(walk)
        assert np.isnan(hl) or hl > 50, f"random walk gave a suspiciously short half-life {hl}"


def test_is_i1_classification():
    # A random walk is I(1); a stationary AR(1) is I(0); a pure line/const is not I(1).
    walk = _independent_walk(n=1000, seed=7)
    assert is_i1(walk)
    rng = np.random.default_rng(8)
    stationary = np.zeros(1000)
    for t in range(1, 1000):
        stationary[t] = 0.5 * stationary[t - 1] + rng.normal(0, 1)  # rho=0.5 => clearly I(0)
    assert not is_i1(stationary)


def test_requires_both_legs_i1():
    # If one leg is stationary (I(0)), the EG precondition fails and the pair must not be
    # flagged cointegrated even if the test statistic looks extreme.
    x = _independent_walk(n=1000, seed=9)
    rng = np.random.default_rng(10)
    y_stationary = np.zeros(1000)
    for t in range(1, 1000):
        y_stationary[t] = 0.3 * y_stationary[t - 1] + rng.normal(0, 1)
    res = analyze_pair(y_stationary, x)
    assert not res.y_is_i1
    assert not res.is_cointegrated


def test_analysis_ignores_future_data():
    # No-lookahead pin at this layer: the result for a window depends ONLY on that window.
    # Build two series identical up to k, then diverge wildly AFTER k ("the future"). The
    # analysis on [:k] must be byte-identical — proving no function reaches past its argument.
    y_full, x_full = _cointegrated_pair(n=1500, seed=11)
    k = 1000
    y2, x2 = y_full.copy(), x_full.copy()
    y2[k:] += 100.0
    x2[k:] *= -3.0
    r1 = analyze_pair(y_full[:k], x_full[:k])
    r2 = analyze_pair(y2[:k], x2[:k])
    assert r1.hedge_ratio == r2.hedge_ratio
    assert r1.eg_pvalue == r2.eg_pvalue
    assert r1.eg_stat == r2.eg_stat
    assert (r1.half_life == r2.half_life) or (np.isnan(r1.half_life) and np.isnan(r2.half_life))


def test_analyze_both_directions_picks_stronger():
    y, x = _cointegrated_pair(seed=12)
    chosen = analyze_both_directions(y, x, a_name="Y", b_name="X")
    fwd = analyze_pair(y, x, y_name="Y", x_name="X")
    bwd = analyze_pair(x, y, y_name="X", x_name="Y")
    # The chosen direction must be the more negative (stronger) EG statistic.
    assert chosen.eg_stat == min(fwd.eg_stat, bwd.eg_stat)


def test_rejects_nan_and_short_input():
    y, x = _cointegrated_pair(n=50)
    y_bad = y.copy()
    y_bad[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        analyze_pair(y_bad, x)
    with pytest.raises(ValueError, match=">=30"):
        analyze_pair(y[:10], x[:10])


def test_mismatched_shapes_and_degenerate_x_raise():
    y, x = _cointegrated_pair(n=100)
    with pytest.raises(ValueError, match="same shape"):
        hedge_ratio_ols(y, x[:-1])
    with pytest.raises(ValueError, match="zero variance"):
        hedge_ratio_ols(y, np.full_like(y, 3.0))
