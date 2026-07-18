"""Engle-Granger cointegration for pairs selection.

Why Engle-Granger (not Johansen)? EG is a two-step, single-equation test for one pair:
regress one leg on the other, then test the residual spread for stationarity. Johansen
handles k>2 assets and multiple cointegrating vectors at once — overkill (and harder to
defend) for classic two-leg pairs trading. We pick EG deliberately and can say why.

Interview traps this module is built to survive:
  * Cointegration != correlation. Two series can be 0.99 correlated and share no stationary
    spread (both trending). We test the *spread* for a unit root, not the price correlation.
  * Both legs must be I(1). EG is only valid if each leg has a unit root in levels and is
    stationary in first differences. If a leg is already I(0), the two-step test is
    misspecified and its p-value is not interpretable. `analyze_pair` checks this (`is_i1`)
    and, by default, refuses to flag a pair whose legs are not both I(1).
  * Right critical values. The residual of a fitted cointegrating regression has ADF critical
    values that differ from a standard ADF (you estimated the cointegrating vector, which uses
    up information). We report `statsmodels.tsa.stattools.coint`'s p-value, which uses the
    proper Engle-Granger (MacKinnon, N=2) critical values, and keep the plain ADF only as a
    cross-check. The cross-check ADF is run with `regression="n"` (like coint's internal ADF),
    so the ONLY difference between the two p-values is the critical-value set — which is the
    whole point being illustrated.
  * Order dependence. EG is asymmetric: regressing y~x and x~y give different residuals and
    can disagree at the margin. `analyze_pair` fixes an explicit (y, x) order; use
    `analyze_both_directions` to run both and keep the stronger, and record which you chose.
  * No lookahead. These functions estimate on WHATEVER window they are handed and never reach
    past it — pinned by `test_analysis_ignores_future_data`. The separate invariant that a
    *trading decision's* hedge ratio uses only data up to that decision is enforced by the
    walk-forward / backtest layer (Phase 2+), where it gets its own pinned test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint


@dataclass(frozen=True)
class CointegrationResult:
    """Everything needed to defend a pair, in one object."""

    y_name: str
    x_name: str
    hedge_ratio: float  # beta in y = intercept + beta * x  (units of y per unit of x)
    intercept: float
    eg_stat: float  # Engle-Granger test statistic (more negative = stronger)
    eg_pvalue: float  # p-value with proper EG/MacKinnon (N=2) critical values
    adf_resid_pvalue: float  # plain ADF (regression="n") on residuals — cross-check only
    half_life: float  # mean-reversion half-life in periods; nan if not mean-reverting
    n_obs: int
    y_is_i1: bool  # y has a unit root in levels AND is stationary in first differences
    x_is_i1: bool
    is_cointegrated: bool


def is_i1(series: np.ndarray | pd.Series, *, alpha: float = 0.05) -> bool:
    """True if `series` is integrated of order 1: a unit root in levels (ADF fails to reject)
    AND stationary in first differences (ADF rejects). This is the precondition for a valid
    Engle-Granger test — cointegrating two series that are not both I(1) is meaningless.
    """
    s = np.asarray(series, dtype=float)
    if s.size < 30:
        raise ValueError(f"need >=30 observations to assess I(1), got {s.size}")
    p_level = float(adfuller(s, autolag="aic")[1])
    p_diff = float(adfuller(np.diff(s), autolag="aic")[1])
    return bool(p_level > alpha and p_diff < alpha)


def hedge_ratio_ols(y: np.ndarray | pd.Series, x: np.ndarray | pd.Series) -> tuple[float, float, np.ndarray]:
    """OLS static hedge ratio for y = intercept + beta * x.

    Returns (beta, intercept, residuals). The residual series IS the spread we trade.
    """
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if y_arr.shape != x_arr.shape:
        raise ValueError(f"y and x must be the same shape, got {y_arr.shape} vs {x_arr.shape}")
    if np.var(x_arr) == 0.0:
        raise ValueError("x has zero variance — hedge ratio is undefined")
    design = sm.add_constant(x_arr)
    fit = sm.OLS(y_arr, design).fit()
    intercept, beta = float(fit.params[0]), float(fit.params[1])
    resid = y_arr - (intercept + beta * x_arr)
    return beta, intercept, resid


def half_life(spread: np.ndarray | pd.Series) -> float:
    """Half-life of mean reversion from a linearized Ornstein-Uhlenbeck / AR(1) fit.

    Fit Δs_t = a + b * s_{t-1} + e. If b < 0 the spread is mean-reverting and the half-life
    (periods to close half the gap to the mean) is -ln(2) / b — the common Ernie-Chan
    convention, equal to the exact AR(1) half-life -ln(2)/ln(1+b) to first order in b. If
    b >= 0 there is no mean reversion and we return nan (a signal the pair is untradeable).

    Caveats to state out loud:
      * A finite half-life does NOT by itself establish mean reversion — finite-sample
        (Kendall / Dickey-Fuller) bias makes b̂ biased negative even for a random walk, so a
        non-mean-reverting series can return a large-but-finite half-life. Mean reversion is
        established by the cointegration TEST (eg_pvalue), not by this estimator.
      * That same bias makes b̂ too negative in small samples, so the half-life is biased
        SHORT — read it as optimistic (pairs look more tradeable than they are).
    """
    s = np.asarray(spread, dtype=float)
    if s.size < 3:
        return float("nan")
    s_lag = s[:-1]
    delta = np.diff(s)
    design = sm.add_constant(s_lag)
    b = float(sm.OLS(delta, design).fit().params[1])
    if b >= 0:
        return float("nan")
    return float(-np.log(2.0) / b)


def analyze_pair(
    y: np.ndarray | pd.Series,
    x: np.ndarray | pd.Series,
    *,
    y_name: str = "y",
    x_name: str = "x",
    alpha: float = 0.05,
    max_half_life: float | None = None,
    min_half_life: float = 1.0,
    require_i1: bool = True,
) -> CointegrationResult:
    """Full Engle-Granger analysis of an ordered pair (y regressed on x).

    A pair is flagged cointegrated only if ALL of:
      * the Engle-Granger p-value (proper critical values) is below `alpha`;
      * the spread has a finite, tradeable mean-reversion half-life — at least
        `min_half_life` (a spread reverting in <1 period is microstructure noise, not an
        edge) and, if `max_half_life` is supplied by the caller (the holding horizon), at
        most that (a spread slower than the horizon is untradeable). By default
        `max_half_life=None`, so the upper bound is OPT-IN;
      * both legs are I(1) when `require_i1=True` (default) — the EG precondition.

    Note on cost: `require_i1` runs ADF on each leg's levels and differences. In a scanner,
    I(1)-ness is a per-SERIES property — compute it once per symbol and pass `require_i1=False`
    here — rather than paying for it on every candidate pair.
    """
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if y_arr.shape != x_arr.shape:
        raise ValueError(f"y and x must be the same shape, got {y_arr.shape} vs {x_arr.shape}")
    if y_arr.ndim != 1:
        raise ValueError("analyze_pair expects 1-D series")
    if np.isnan(y_arr).any() or np.isnan(x_arr).any():
        raise ValueError("input series contain NaNs — align and clean before testing")
    n = y_arr.size
    if n < 30:
        raise ValueError(f"need >=30 observations for a meaningful test, got {n}")

    beta, intercept, resid = hedge_ratio_ols(y_arr, x_arr)

    # Engle-Granger test with proper (MacKinnon, N=2) critical values for a cointegrating
    # residual. `coint` internally runs a residual ADF with no deterministic term.
    eg_stat, eg_pvalue, _ = coint(y_arr, x_arr, trend="c", autolag="aic")

    # Plain ADF on the fitted residual — cross-check ONLY. Run with regression="n" to match
    # coint's internal ADF, so the ONLY difference from eg_pvalue is the critical-value set
    # (standard N=1 here vs proper N=2 in coint). Never report this as the headline.
    adf_resid_pvalue = float(adfuller(resid, regression="n", autolag="aic")[1])

    y_i1 = is_i1(y_arr, alpha=alpha) if require_i1 else True
    x_i1 = is_i1(x_arr, alpha=alpha) if require_i1 else True

    hl = half_life(resid)
    hl_ok = np.isfinite(hl) and hl >= min_half_life and (max_half_life is None or hl <= max_half_life)
    is_coint = bool(eg_pvalue < alpha and hl_ok and y_i1 and x_i1)

    return CointegrationResult(
        y_name=y_name,
        x_name=x_name,
        hedge_ratio=beta,
        intercept=intercept,
        eg_stat=float(eg_stat),
        eg_pvalue=float(eg_pvalue),
        adf_resid_pvalue=adf_resid_pvalue,
        half_life=hl,
        n_obs=n,
        y_is_i1=bool(y_i1),
        x_is_i1=bool(x_i1),
        is_cointegrated=is_coint,
    )


def analyze_both_directions(
    a: np.ndarray | pd.Series,
    b: np.ndarray | pd.Series,
    *,
    a_name: str = "a",
    b_name: str = "b",
    **kwargs,
) -> CointegrationResult:
    """Run Engle-Granger both ways (a~b and b~a) and return the stronger result.

    EG is order-dependent, so "which leg is dependent?" is a real interview question. The
    explicit, defensible rule here: keep the direction with the more negative EG statistic
    (stronger evidence against a unit root in the spread). The returned object's y_name/x_name
    record the direction actually chosen.
    """
    forward = analyze_pair(a, b, y_name=a_name, x_name=b_name, **kwargs)
    backward = analyze_pair(b, a, y_name=b_name, x_name=a_name, **kwargs)
    return forward if forward.eg_stat <= backward.eg_stat else backward
