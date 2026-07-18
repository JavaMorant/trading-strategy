"""Engle-Granger cointegration for pairs selection.

Why Engle-Granger (not Johansen)? EG is a two-step, single-equation test for one pair:
regress one leg on the other, then test the residual spread for stationarity. Johansen
handles k>2 assets and multiple cointegrating vectors at once — overkill (and harder to
defend) for classic two-leg pairs trading. We pick EG deliberately and can say why.

Interview traps this module is built to survive:
  * Cointegration != correlation. Two series can be 0.99 correlated and share no stationary
    spread (both trending). We test the *spread* for a unit root, not the price correlation.
  * Right critical values. The residual of a fitted cointegrating regression has ADF critical
    values that differ from a standard ADF (you estimated the cointegrating vector, which uses
    up information). We report `statsmodels.tsa.stattools.coint`'s p-value, which uses the
    proper Engle-Granger (MacKinnon) critical values, and keep the plain ADF only as a cross-
    check — never as the headline.
  * Order dependence. EG is asymmetric: regressing y~x and x~y give different residuals and
    can disagree at the margin. `analyze_pair` fixes an explicit (y, x) order; the pair scanner
    is responsible for choosing/recording it.
  * No lookahead. These functions estimate on whatever window they are handed. The hedge ratio
    for a trading decision must be fit ONLY on data up to that decision — enforced by the
    walk-forward / backtest layer, not here. See tests for the pinned invariant.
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
    eg_pvalue: float  # p-value with proper EG/MacKinnon critical values
    adf_resid_pvalue: float  # plain ADF on residuals — cross-check only, NOT the headline
    half_life: float  # mean-reversion half-life in periods; nan if not mean-reverting
    n_obs: int
    is_cointegrated: bool


def hedge_ratio_ols(y: np.ndarray | pd.Series, x: np.ndarray | pd.Series) -> tuple[float, float, np.ndarray]:
    """OLS static hedge ratio for y = intercept + beta * x.

    Returns (beta, intercept, residuals). The residual series IS the spread we trade.
    """
    y_arr = np.asarray(y, dtype=float)
    x_arr = np.asarray(x, dtype=float)
    if y_arr.shape != x_arr.shape:
        raise ValueError(f"y and x must be the same shape, got {y_arr.shape} vs {x_arr.shape}")
    design = sm.add_constant(x_arr)
    fit = sm.OLS(y_arr, design).fit()
    intercept, beta = float(fit.params[0]), float(fit.params[1])
    resid = y_arr - (intercept + beta * x_arr)
    return beta, intercept, resid


def half_life(spread: np.ndarray | pd.Series) -> float:
    """Half-life of mean reversion from a discrete Ornstein-Uhlenbeck fit.

    Fit Δs_t = a + b * s_{t-1} + e. If b < 0 the spread is mean-reverting and the half-life
    (periods to close half the gap to the mean) is -ln(2) / b. If b >= 0 there is no mean
    reversion and we return nan — a signal the "pair" should not be traded.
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
) -> CointegrationResult:
    """Full Engle-Granger analysis of an ordered pair (y regressed on x).

    A pair is flagged cointegrated only if BOTH:
      * the Engle-Granger p-value (proper critical values) is below `alpha`, AND
      * the spread has a finite, sensible mean-reversion half-life
        (min_half_life <= hl <= max_half_life). A spread that reverts in <1 period is noise;
        one that takes longer than the holding horizon is untradeable. Statistical
        cointegration without a tradeable half-life is not an edge.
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

    # Engle-Granger test with proper (MacKinnon) critical values for a cointegrating residual.
    eg_stat, eg_pvalue, _ = coint(y_arr, x_arr, trend="c", autolag="aic")

    # Plain ADF on the fitted residual — cross-check only. Its p-value is optimistic here
    # because it ignores that the cointegrating vector was estimated; never report it as the
    # headline, but a wild disagreement with the EG p-value is worth noticing.
    adf_resid_pvalue = float(adfuller(resid, autolag="aic")[1])

    hl = half_life(resid)
    hl_ok = np.isfinite(hl) and hl >= min_half_life and (max_half_life is None or hl <= max_half_life)
    is_coint = bool(eg_pvalue < alpha and hl_ok)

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
        is_cointegrated=is_coint,
    )
