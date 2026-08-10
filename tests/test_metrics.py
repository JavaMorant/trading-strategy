"""Metrics, pinned against hand-worked arithmetic — especially the deflated Sharpe.

The deflated Sharpe is the single most valuable claim in this project, so it is tested the way
a claim should be: against numbers computed on paper from the published formula, not against
whatever the implementation happened to return the first time it ran.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from stat_arb.metrics import (
    EULER_MASCHERONI,
    annualised_sharpe,
    annualised_turnover,
    cagr,
    deflated_sharpe_ratio,
    drawdown_series,
    effective_trial_count,
    equity_curve,
    expected_max_sharpe,
    max_drawdown,
    probabilistic_sharpe_ratio,
    psr_from_moments,
    return_moments,
    sharpe_standard_error,
    summarise,
)


# ---------------------------------------------------------------------------------------
# Return-series metrics vs hand-worked values
# ---------------------------------------------------------------------------------------


def test_equity_curve_and_cagr_compound_rather_than_sum():
    # Four periods of exactly +10%: 1.1^4 = 1.4641. Summing would say 1.40.
    r = pd.Series([0.1, 0.1, 0.1, 0.1])
    assert float(equity_curve(r).iloc[-1]) == pytest.approx(1.4641, abs=1e-12)
    # CAGR at 2 periods/year over 4 periods = 2 years: 1.4641^(2/4) - 1 = 1.1^2 - 1 = 0.21.
    assert cagr(r, periods_per_year=2) == pytest.approx(0.21, abs=1e-12)


def test_cagr_is_nan_after_a_wipeout_rather_than_a_number():
    # -100% in one bar takes equity to exactly zero; a growth rate there is meaningless.
    assert math.isnan(cagr(pd.Series([0.1, -1.0, 0.5])))


def test_max_drawdown_is_measured_on_compounded_equity_and_is_signed():
    # +25%, -20%, -20%: equity 1.25 -> 1.0 -> 0.8. Peak 1.25, trough 0.8 -> -36%.
    r = pd.Series([0.25, -0.20, -0.20])
    assert max_drawdown(r) == pytest.approx(0.8 / 1.25 - 1.0, abs=1e-12)
    assert max_drawdown(r) == pytest.approx(-0.36, abs=1e-12)
    dd = drawdown_series(r)
    assert (dd <= 1e-15).all(), "drawdown must never be positive"
    assert dd.iloc[0] == pytest.approx(0.0, abs=1e-15), "a new high is a zero drawdown"


def test_annualised_sharpe_is_mean_over_sample_std_times_root_periods():
    r = pd.Series([0.01, -0.005, 0.02, 0.0, 0.003])
    expected = r.mean() / r.std(ddof=1) * math.sqrt(252)
    assert annualised_sharpe(r) == pytest.approx(expected, abs=1e-12)
    assert math.isnan(annualised_sharpe(pd.Series([0.01] * 5))), "zero vol has no Sharpe"


def test_sharpe_standard_error_matches_lo_2002_by_hand():
    # S = 1.0 annualised over 378 daily obs. Per period S = 1/sqrt(252).
    # se_period = sqrt((1 + 0.5/252)/378); annualised = * sqrt(252).
    s_period = 1.0 / math.sqrt(252)
    expected = math.sqrt((1.0 + 0.5 * s_period**2) / 378) * math.sqrt(252)
    assert sharpe_standard_error(1.0, 378) == pytest.approx(expected, abs=1e-12)
    # The headline consequence, stated as a number: a Sharpe of 1 over 1.5 years is a t of ~1.2.
    assert expected == pytest.approx(0.818, abs=5e-3)
    assert 1.0 / expected == pytest.approx(1.22, abs=0.02)


def test_sharpe_standard_error_shrinks_with_the_square_root_of_sample_length():
    assert sharpe_standard_error(1.0, 400) / sharpe_standard_error(1.0, 100) == pytest.approx(0.5, abs=1e-3)


def test_annualised_turnover_counts_both_legs_and_both_directions():
    # One completed pair round trip in a 252-day year: 2 units in, 2 units out.
    turn = pd.Series(np.zeros(252))
    turn.iloc[10] = 2.0
    turn.iloc[30] = 2.0
    assert annualised_turnover(turn) == pytest.approx(4.0, abs=1e-12)


def test_summarise_reports_the_interval_not_just_the_point():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0004, 0.005, 500))
    trades = pd.DataFrame({"net_return": [0.01, 0.02, -0.03, 0.005]})
    s = summarise(r, turnover=pd.Series(np.full(500, 0.02)), trades=trades)
    assert s.n_obs == 500
    assert s.sharpe_se > 0 and s.sharpe_t_stat == pytest.approx(s.sharpe / s.sharpe_se, abs=1e-12)
    assert s.max_drawdown <= 0
    assert s.n_trades == 4 and s.hit_rate == pytest.approx(0.75, abs=1e-12)
    assert s.ann_turnover == pytest.approx(0.02 * 252, abs=1e-12)


# ---------------------------------------------------------------------------------------
# Deflated Sharpe: the hand-worked cases
# ---------------------------------------------------------------------------------------


def test_expected_max_sharpe_hand_worked_at_n_equals_two():
    """SR* for N = 2, sigma_SR = 1, entirely on paper.

        Z^-1(1 - 1/2)     = Z^-1(0.5)        = 0                    (exact, by symmetry)
        Z^-1(1 - 1/(2e))  = Z^-1(0.81606028) = 0.90045260
        SR* = (1 - g)*0 + g*0.90045260, g = 0.5772156649
            = 0.5772156649 * 0.90045260
            = 0.51975534
    """
    assert norm.ppf(0.5) == pytest.approx(0.0, abs=1e-15)
    second = norm.ppf(1.0 - 1.0 / (2.0 * math.e))
    assert second == pytest.approx(0.90045260, abs=1e-8)
    by_hand = (1.0 - EULER_MASCHERONI) * 0.0 + EULER_MASCHERONI * 0.90045260
    assert by_hand == pytest.approx(0.51975534, abs=1e-8)
    assert expected_max_sharpe(1.0, 2) == pytest.approx(0.51975534, abs=1e-7)


def test_expected_max_sharpe_hand_worked_at_the_grid_size_used_here():
    """N = 36 (this project's grid), sigma_SR = 1:

        Z^-1(1 - 1/36)    = Z^-1(0.97222222) = 1.91450583
        Z^-1(1 - 1/(36e)) = Z^-1(0.98978258) = 2.31821302
        SR* = 0.4227843351*1.91450583 + 0.5772156649*2.31821302 = 2.14753194

    Read it out loud: try 36 configurations with NO edge and the best of them still shows a
    Sharpe 2.15 standard deviations above the trial mean. That is the whole argument.
    """
    a, b = norm.ppf(1.0 - 1.0 / 36), norm.ppf(1.0 - 1.0 / (36 * math.e))
    assert a == pytest.approx(1.91450583, abs=1e-8)
    assert b == pytest.approx(2.31821302, abs=1e-8)
    assert expected_max_sharpe(1.0, 36) == pytest.approx(2.14753194, abs=1e-7)


def test_expected_max_sharpe_is_linear_in_the_trial_spread_so_units_cannot_drift():
    """Unit-agnostic by construction: annualised in, annualised out. This is the property that
    stops a per-period SR* being compared against an annualised observed Sharpe — a factor of
    sqrt(252) error that would make every strategy look certain."""
    base = expected_max_sharpe(1.0, 36)
    assert expected_max_sharpe(0.3, 36) == pytest.approx(0.3 * base, abs=1e-12)
    assert expected_max_sharpe(0.3 * math.sqrt(252), 36) == pytest.approx(
        math.sqrt(252) * expected_max_sharpe(0.3, 36), abs=1e-9
    )


def test_expected_max_sharpe_grows_with_the_number_of_trials():
    seq = [expected_max_sharpe(0.5, n) for n in (2, 5, 10, 36, 100, 500)]
    assert all(b > a for a, b in zip(seq, seq[1:])), "more trials must raise the null benchmark"
    assert expected_max_sharpe(0.5, 1) == 0.0, "one trial is not a maximum of anything"
    assert expected_max_sharpe(0.0, 36) == 0.0, "identical trials cannot be a lucky best-of-N"


def test_psr_hand_worked_case():
    """The full PSR arithmetic on paper.

        SR = 0.1 per period, SR* = 0, T = 101, skew = 0, kurtosis = 3 (normal)
        denominator = sqrt(1 - 0*0.1 + (3-1)/4 * 0.1^2) = sqrt(1 + 0.005) = 1.00249688
        numerator   = (0.1 - 0) * sqrt(101 - 1) = 0.1 * 10 = 1.0
        z           = 1.0 / 1.00249688 = 0.99750934
        PSR         = Z(0.99750934) = 0.84074133
    """
    denom = math.sqrt(1.0 + 0.005)
    assert denom == pytest.approx(1.00249688, abs=1e-8)
    z = 1.0 / denom
    assert z == pytest.approx(0.99750934, abs=1e-8)
    assert float(norm.cdf(0.99750934)) == pytest.approx(0.84074133, abs=1e-8)
    got = psr_from_moments(0.1, benchmark_period=0.0, n_obs=101, skew=0.0, kurtosis=3.0)
    assert got == pytest.approx(0.84074133, abs=1e-7)


def test_psr_is_exactly_one_half_when_the_observed_sharpe_equals_the_benchmark():
    """Z(0) = 0.5 regardless of sample length, skew or kurtosis. The cleanest hand check there
    is, and the sanity anchor: a strategy exactly at the best-of-N null has a coin-flip chance
    of a positive true Sharpe."""
    for n_obs, skew, kurt in [(30, 0.0, 3.0), (5000, -1.4, 12.0), (250, 0.7, 4.5)]:
        assert psr_from_moments(
            0.08, benchmark_period=0.08, n_obs=n_obs, skew=skew, kurtosis=kurt
        ) == pytest.approx(0.5, abs=1e-12)


def test_psr_under_normality_is_exactly_lo_2002_with_t_minus_one():
    """The identity that makes both statistics one statement instead of two.

    With skew 0 and kurtosis 3 the PSR denominator is sqrt(1 + SR^2/2) — Lo's iid standard-error
    numerator — so PSR = Z[(SR - SR*) / se_Lo] with T-1 in place of T.
    """
    sharpe_ann, n_obs = 1.3, 500
    s_period = sharpe_ann / math.sqrt(252)
    se_period = math.sqrt((1.0 + 0.5 * s_period**2) / (n_obs - 1))
    lo_equivalent = float(norm.cdf(s_period / se_period))
    psr = psr_from_moments(s_period, benchmark_period=0.0, n_obs=n_obs, skew=0.0, kurtosis=3.0)
    assert psr == pytest.approx(lo_equivalent, abs=1e-12)


def test_psr_punishes_negative_skew_and_fat_tails():
    """The direction people get wrong. A book that wins most days and loses badly sometimes —
    i.e. every mean-reversion strategy, this one included — has a LOWER probability of a real
    edge than its point Sharpe suggests, because the Sharpe estimate is less reliable."""
    normal = psr_from_moments(0.08, benchmark_period=0.0, n_obs=500, skew=0.0, kurtosis=3.0)
    skewed = psr_from_moments(0.08, benchmark_period=0.0, n_obs=500, skew=-1.5, kurtosis=3.0)
    fat = psr_from_moments(0.08, benchmark_period=0.0, n_obs=500, skew=0.0, kurtosis=12.0)
    assert skewed < normal, "negative skew must lower the PSR"
    assert fat < normal, "fat tails must lower the PSR"


def test_psr_raises_rather_than_returning_nan_on_an_impossible_variance_term():
    with pytest.raises(ValueError, match="variance term is non-positive"):
        psr_from_moments(2.0, benchmark_period=0.0, n_obs=100, skew=5.0, kurtosis=1.0)


def test_deflated_sharpe_is_lower_than_the_undeflated_psr_on_the_same_series():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0.0005, 0.005, 800))
    trials = list(rng.normal(0.9, 0.4, 36))
    res = deflated_sharpe_ratio(r, trials)
    assert res.n_trials == 36
    assert res.expected_max_sharpe_ann > 0
    assert res.deflated_sharpe < res.psr_vs_zero, "deflation must cost something"
    assert 0.0 <= res.deflated_sharpe <= 1.0


def test_deflated_sharpe_falls_as_the_trial_count_rises_on_identical_returns():
    """The claim the whole module exists to make computable: the same equity curve is worth
    less the more configurations you tried to find it."""
    rng = np.random.default_rng(11)
    r = pd.Series(rng.normal(0.0006, 0.005, 900))
    trials = list(rng.normal(1.0, 0.5, 40))
    values = [deflated_sharpe_ratio(r, trials, n_trials=n).deflated_sharpe for n in (2, 10, 40, 400)]
    assert all(b < a for a, b in zip(values, values[1:]))


def test_deflated_sharpe_matches_the_formula_recomputed_from_its_own_reported_inputs():
    """Every field of the result is an input to the published formula, so the object can be
    checked against the paper without re-running the code that produced it."""
    rng = np.random.default_rng(3)
    r = pd.Series(rng.normal(0.0004, 0.006, 700))
    trials = list(rng.normal(0.8, 0.35, 36))
    res = deflated_sharpe_ratio(r, trials)

    assert res.trial_sharpe_std_ann == pytest.approx(float(np.std(trials, ddof=1)), abs=1e-12)
    assert res.expected_max_sharpe_ann == pytest.approx(
        expected_max_sharpe(res.trial_sharpe_std_ann, 36), abs=1e-12
    )
    scale = math.sqrt(252)
    assert res.deflated_sharpe == pytest.approx(
        psr_from_moments(
            res.observed_sharpe_ann / scale,
            benchmark_period=res.expected_max_sharpe_ann / scale,
            n_obs=res.n_obs,
            skew=res.skew,
            kurtosis=res.kurtosis,
        ),
        abs=1e-12,
    )
    assert (res.skew, res.kurtosis) == return_moments(r)


def test_deflated_sharpe_refuses_a_single_trial():
    r = pd.Series(np.random.default_rng(1).normal(0.0005, 0.005, 300))
    with pytest.raises(ValueError, match="single trial"):
        deflated_sharpe_ratio(r, [1.2])


def test_probabilistic_sharpe_ratio_is_the_no_deflation_special_case():
    r = pd.Series(np.random.default_rng(5).normal(0.0005, 0.005, 600))
    trials = list(np.random.default_rng(6).normal(1.0, 0.3, 20))
    assert probabilistic_sharpe_ratio(r) == pytest.approx(
        deflated_sharpe_ratio(r, trials).psr_vs_zero, abs=1e-12
    )


def test_effective_trial_count_is_one_for_a_duplicated_grid_and_n_for_an_independent_one():
    rng = np.random.default_rng(42)
    base = rng.normal(0, 0.01, 600)
    identical = pd.DataFrame({f"c{i}": base for i in range(10)})
    assert effective_trial_count(identical) == pytest.approx(1.0, abs=1e-6)

    independent = pd.DataFrame({f"c{i}": rng.normal(0, 0.01, 600) for i in range(10)})
    # Sampling noise keeps it just under 10 on a finite sample; the point is that it is close.
    assert 8.5 < effective_trial_count(independent) <= 10.0


def test_effective_trial_count_lands_between_the_extremes_for_a_correlated_grid():
    """What a real parameter sweep looks like: one common factor plus a little idiosyncratic
    noise per configuration. Ten trials, effectively far fewer bets."""
    rng = np.random.default_rng(9)
    factor = rng.normal(0, 0.01, 800)
    grid = pd.DataFrame({f"c{i}": factor + rng.normal(0, 0.002, 800) for i in range(10)})
    n_eff = effective_trial_count(grid)
    assert 1.0 < n_eff < 4.0, f"a 0.96-correlated grid is not 10 independent trials (got {n_eff})"


def test_effective_trial_count_drops_configurations_that_never_traded():
    rng = np.random.default_rng(13)
    grid = pd.DataFrame({f"c{i}": rng.normal(0, 0.01, 300) for i in range(4)})
    grid["dead"] = 0.0  # a configuration that never took a position
    assert effective_trial_count(grid) == pytest.approx(
        effective_trial_count(grid.drop(columns="dead")), abs=1e-12
    )
