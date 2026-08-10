"""Performance metrics, and the one that matters: the DEFLATED Sharpe ratio.

CAGR, Sharpe, max drawdown and turnover are arithmetic. The deflated Sharpe is the point of
the module — it is what turns "I ran a backtest" into "I know backtests lie", and it is
computed here from the REAL trial count and the REAL variance of the trial Sharpes, never
asserted.

## Units: every public Sharpe here is ANNUALISED

The DSR/PSR algebra is defined on PER-PERIOD (daily) Sharpes — `sqrt(T-1)` is the standard
error of a per-period estimate, so feeding it an annualised Sharpe overstates the t-statistic
by sqrt(252) and turns every strategy into a certainty. The conversion happens inside these
functions; every argument and every field named `*_ann` is annualised, every field named
`*_period` is per-period, and `psr_from_moments` (the primitive) is per-period only and says so
in its signature. This is the single easiest place in the project to be silently wrong by a
factor of 15.9, which is why it is spelled out rather than left to a convention.

## The deflated Sharpe, in one paragraph

If you try N strategies with **zero** true edge, the best of them still has a positive Sharpe —
that is what a maximum of N draws does. Bailey & Lopez de Prado (2014) make that precise: the
expected maximum Sharpe under the null is

    SR* = sigma_SR * [ (1 - g) * Z^-1(1 - 1/N) + g * Z^-1(1 - 1/(N*e)) ]

where `sigma_SR` is the standard deviation of the Sharpes ACROSS your trials, `g` is the
Euler-Mascheroni constant and `Z^-1` the inverse normal CDF. The deflated Sharpe is then the
probabilistic Sharpe ratio measured against that benchmark instead of against zero:

    DSR = Z[ (SR_hat - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR_hat + (g4 - 1)/4 * SR_hat^2) ]

read as **P(true Sharpe > 0)** given how many things were tried, how long the sample is, and
how non-normal the returns are (`g3` = skew, `g4` = kurtosis, non-excess, normal = 3).

## Interview traps this module is built to survive

  * **The clustered trial count double-counts the correlation, and the paper's N is the one to
    quote.** The tempting argument is that a 36-combination grid on overlapping parameters is
    not 36 independent bets, so N should be shrunk. It is already shrunk. `SR* = sigma_SR *
    f(N)`, and `sigma_SR` here is the SAMPLE standard deviation of the 36 realised trial
    Sharpes — a statistic that collapses on its own when the trials are correlated (36 identical
    strategies give sigma_SR = 0, pinned in the tests). Replacing N with `effective_trial_count`
    applies the same correction a second time, and both applications push the null benchmark
    DOWN: on this project SR* halves (1.224 -> 0.597) and the DSR quadruples (0.121 -> 0.510).
    So raw N is what Bailey & Lopez de Prado specify and what the headline uses; the clustered
    column is a heuristic that is ANTI-conservative by an unquantified amount, and it is
    reported as a sensitivity rather than as the more accurate figure. "Why did you deflate by
    3.97 when the paper says N?" has an answer, and the answer is not "because it is better".
  * **N is also not honest if you only count the final grid.** Every configuration ever tried
    over the project's life counts, including the ones abandoned before the grid was written
    down. The grid here is the only tuning that happened, by construction — the walk-forward is
    the first and only place parameters are chosen — but the honest statement is "N from the
    committed grid", not "N = every idea I ever had".
  * **The DSR is not a free pass for a short sample.** `sqrt(T - 1)` means 500 observations of
    a Sharpe-1 strategy is still a t-statistic of ~1.4. Deflation makes an over-tried number
    smaller; it cannot make a short sample longer.
  * **Skew and kurtosis move it, and in the direction people don't expect.** Negative skew and
    fat tails INFLATE the denominator, so a strategy that makes money most days and loses a lot
    occasionally (i.e. every mean-reversion strategy, including this one) gets a LOWER DSR than
    its point Sharpe suggests. Pinned as a test.
  * **A Sharpe with no standard error is a decoration.** `sharpe_standard_error` is Lo (2002),
    se(S) = sqrt((1 + S^2/2)/T), and it is why the headline is quoted as an interval. Under
    normality the PSR is exactly `Z[(SR_hat - benchmark)/se_Lo]` with T-1 in place of T — the
    two are the same statement, and that identity is pinned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import kurtosis as _kurtosis
from scipy.stats import norm
from scipy.stats import skew as _skew

TRADING_DAYS = 252
EULER_MASCHERONI = 0.5772156649015329


# --------------------------------------------------------------------------------------
# Return-series metrics
# --------------------------------------------------------------------------------------


def _clean(returns: pd.Series | Sequence[float]) -> np.ndarray:
    r = np.asarray(returns, dtype=float)
    return r[np.isfinite(r)]


def annualised_sharpe(returns: pd.Series | Sequence[float], *, periods_per_year: int = TRADING_DAYS) -> float:
    """mean/std * sqrt(periods_per_year), with NO risk-free subtraction.

    Deliberate, and the opposite of the usual error: a self-financing long-short book's P&L is
    ALREADY an excess return over cash (the capital sits in the margin account earning the
    risk-free rate whatever the strategy does — see `backtest.py`), so subtracting T-bills would
    double-count. Over a window with ~5% cash rates that is a material difference from a
    long-only backtest, and it is the answer to "is that Sharpe on excess returns?".

    Uses the sample std (ddof=1). Returns nan on a degenerate series rather than inf.
    """
    r = _clean(returns)
    if r.size < 2:
        return float("nan")
    sd = float(np.std(r, ddof=1))
    if sd <= 0:
        return float("nan")
    return float(np.mean(r) / sd * math.sqrt(periods_per_year))


def sharpe_standard_error(
    sharpe_ann: float, n_obs: int, *, periods_per_year: int = TRADING_DAYS
) -> float:
    """Lo (2002) standard error of an estimated Sharpe under iid returns, annualised.

        se(S) = sqrt((1 + S^2 / 2) / T)        [per period, then scaled by sqrt(periods)]

    The number that has to be said out loud before the Sharpe is. At S = 1 over 378 daily
    observations se is ~0.82: a t-statistic of 1.2, which does not reject a true Sharpe of zero.
    """
    if n_obs < 2 or not np.isfinite(sharpe_ann):
        return float("nan")
    s_period = sharpe_ann / math.sqrt(periods_per_year)
    return float(math.sqrt((1.0 + 0.5 * s_period**2) / n_obs) * math.sqrt(periods_per_year))


def equity_curve(returns: pd.Series, *, initial: float = 1.0) -> pd.Series:
    """Compounded equity from a per-period simple-return series: initial * prod(1 + r).

    The backtest sums returns within a trade for the ledger (fourth-decimal difference over a
    few-day hold); compounding is a decision that belongs here, at the metrics layer, and it is
    what CAGR and drawdown are both measured on.
    """
    return (1.0 + returns.fillna(0.0)).cumprod() * initial


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Peak-to-current drawdown of the compounded equity curve, as a fraction <= 0."""
    eq = equity_curve(returns)
    return eq / eq.cummax() - 1.0


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough loss, as a NEGATIVE fraction (-0.12 = a 12% drawdown).

    Signed rather than a magnitude so it agrees with `drawdown_series`, which is <= 0 by
    construction. Measured on compounded equity, not on the cumulative sum of returns — those
    differ by more than people expect once a drawdown is deep.
    """
    dd = drawdown_series(returns)
    return float(dd.min()) if len(dd) else float("nan")


def cagr(returns: pd.Series, *, periods_per_year: int = TRADING_DAYS) -> float:
    """Compound annual growth rate implied by the return series.

    Returns nan if the equity curve reaches zero or below — a wiped-out book has no growth
    rate, and reporting a real number there would be worse than reporting nothing.
    """
    r = returns.dropna()
    n = len(r)
    if n == 0:
        return float("nan")
    final = float(equity_curve(r).iloc[-1])
    if final <= 0:
        return float("nan")
    return float(final ** (periods_per_year / n) - 1.0)


def annualised_turnover(turnover: pd.Series, *, periods_per_year: int = TRADING_DAYS) -> float:
    """Gross notional traded per year, in units of capital.

    `turnover` is the backtest's per-bar sum over legs of |change in exposure|, so it already
    counts both legs and both directions. A value of 4.0 means the book turns over its gross
    exposure four times a year — i.e. roughly one completed pair round trip per year per unit
    of capital, since a round trip moves 2 units in and 2 out.
    """
    t = turnover.dropna()
    if len(t) == 0:
        return float("nan")
    return float(t.mean() * periods_per_year)


@dataclass(frozen=True)
class PerformanceSummary:
    """Everything a tearsheet row needs, computed once."""

    n_obs: int
    total_return: float  # compounded, over the whole window
    cagr: float
    ann_return: float  # arithmetic mean * periods_per_year (the Sharpe numerator)
    ann_vol: float
    sharpe: float  # annualised
    sharpe_se: float  # Lo (2002), annualised
    sharpe_t_stat: float
    max_drawdown: float  # negative fraction
    ann_turnover: float
    n_trades: int
    hit_rate: float  # fraction of closed trades with a positive net return


def summarise(
    returns: pd.Series,
    *,
    turnover: pd.Series | None = None,
    trades: pd.DataFrame | None = None,
    periods_per_year: int = TRADING_DAYS,
) -> PerformanceSummary:
    """One row of the tearsheet. `returns` must be NET returns unless you enjoy fiction."""
    r = returns.dropna()
    n = len(r)
    sharpe = annualised_sharpe(r, periods_per_year=periods_per_year)
    se = sharpe_standard_error(sharpe, n, periods_per_year=periods_per_year)
    n_trades = 0 if trades is None else int(len(trades))
    hit = (
        float((trades["net_return"] > 0).mean())
        if trades is not None and n_trades > 0
        else float("nan")
    )
    return PerformanceSummary(
        n_obs=n,
        total_return=float(equity_curve(r).iloc[-1] - 1.0) if n else float("nan"),
        cagr=cagr(r, periods_per_year=periods_per_year),
        ann_return=float(r.mean() * periods_per_year) if n else float("nan"),
        ann_vol=float(r.std(ddof=1) * math.sqrt(periods_per_year)) if n > 1 else float("nan"),
        sharpe=sharpe,
        sharpe_se=se,
        sharpe_t_stat=float(sharpe / se) if np.isfinite(se) and se > 0 else float("nan"),
        max_drawdown=max_drawdown(r),
        ann_turnover=(
            annualised_turnover(turnover, periods_per_year=periods_per_year)
            if turnover is not None
            else float("nan")
        ),
        n_trades=n_trades,
        hit_rate=hit,
    )


# --------------------------------------------------------------------------------------
# Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014)
# --------------------------------------------------------------------------------------


def expected_max_sharpe(trial_sharpe_std: float, n_trials: float) -> float:
    """SR*: the Sharpe you would expect from the BEST of `n_trials` strategies with zero edge.

        SR* = sigma_SR * [ (1 - g) * Z^-1(1 - 1/N) + g * Z^-1(1 - 1/(N*e)) ]

    Unit-agnostic: linear in `trial_sharpe_std`, so annualised in gives annualised out. That
    property is pinned by a test, because it is the only thing keeping the units honest when
    this is called from two places.

    `n_trials <= 1` returns 0.0 — one trial is not a maximum of anything, so there is nothing to
    deflate against. (It is also where the formula would divide by zero: 1 - 1/N = 0.)
    """
    if not np.isfinite(trial_sharpe_std) or trial_sharpe_std < 0:
        raise ValueError(f"trial_sharpe_std must be finite and >= 0, got {trial_sharpe_std}")
    if n_trials <= 1:
        return 0.0
    g = EULER_MASCHERONI
    return float(
        trial_sharpe_std
        * ((1.0 - g) * norm.ppf(1.0 - 1.0 / n_trials) + g * norm.ppf(1.0 - 1.0 / (n_trials * math.e)))
    )


def psr_from_moments(
    sharpe_period: float,
    *,
    benchmark_period: float,
    n_obs: int,
    skew: float,
    kurtosis: float,
) -> float:
    """The probabilistic Sharpe primitive. **Per-period Sharpes only** — see module docstring.

        PSR = Z[ (SR - SR*) * sqrt(T - 1) / sqrt(1 - g3*SR + (g4 - 1)/4 * SR^2) ]

    `kurtosis` is NON-excess (normal = 3). Under normality (g3 = 0, g4 = 3) the denominator
    collapses to sqrt(1 + SR^2/2), which is exactly Lo's iid standard-error numerator — so the
    PSR is Lo's t-test with a benchmark, and that identity is pinned in the tests.

    Raises if the variance term goes non-positive, which extreme skew/kurtosis inputs can do.
    Silently returning nan there would let a broken moment estimate reach the report.
    """
    if n_obs < 2:
        raise ValueError(f"need >= 2 observations for a PSR, got {n_obs}")
    var_term = 1.0 - skew * sharpe_period + 0.25 * (kurtosis - 1.0) * sharpe_period**2
    if not np.isfinite(var_term) or var_term <= 0:
        raise ValueError(
            f"PSR variance term is non-positive ({var_term}); skew={skew}, kurtosis={kurtosis}, "
            f"SR={sharpe_period} — check the moment estimates before trusting anything downstream"
        )
    z = (sharpe_period - benchmark_period) * math.sqrt(n_obs - 1) / math.sqrt(var_term)
    return float(norm.cdf(z))


def return_moments(returns: pd.Series | Sequence[float]) -> tuple[float, float]:
    """(skew, non-excess kurtosis) of a return series — the g3, g4 the PSR wants.

    Plain moment estimators (scipy's `bias=True` default), matching the paper. The unbiased
    variants differ by O(1/T) and would make the pinned hand-worked test unreproducible from
    the formula as written.
    """
    r = _clean(returns)
    if r.size < 3:
        return float("nan"), float("nan")
    return float(_skew(r)), float(_kurtosis(r, fisher=False))


def effective_trial_count(trial_returns: pd.DataFrame) -> float:
    """Independent-ish trial count from the correlation structure of the trial return series.

    A parameter grid is not a set of independent bets: z_entry 1.5 and z_entry 2.0 over the same
    pairs produce ~0.9-correlated P&L. The estimate is the participation ratio of the eigenvalues
    of the trial correlation matrix,

        N_eff = (sum lambda)^2 / sum(lambda^2) = N^2 / sum(lambda^2)

    (the trace of a correlation matrix is N), which is 1 when every trial is the same strategy
    and N when they are mutually uncorrelated.

    ## Read this before passing the result to `deflated_sharpe_ratio(n_trials=...)`

    Doing so applies the correlation correction TWICE, in the flattering direction. `SR* =
    sigma_SR * f(N)`, and `sigma_SR` is estimated as the sample std of the realised trial
    Sharpes — which already collapses when the trials are correlated (identical trials give
    sigma_SR = 0, and hence SR* = 0, with no help from N). Shrinking N on top of an
    already-shrunken sigma_SR lowers the null benchmark a second time for the same reason.

    That makes this an ANTI-conservative sensitivity, not an improvement on the paper's N. It is
    computed and reported because the clustering is real and a reader should see how much of the
    conclusion rests on the trial count — but the headline deflation uses the raw grid size,
    which is what Bailey & Lopez de Prado (2014) specify. Columns that are constant (a
    configuration that never traded) carry no information and are dropped rather than allowed to
    produce a nan correlation.
    """
    df = trial_returns.dropna(how="all")
    usable = df.loc[:, df.std(ddof=1) > 0]
    n = usable.shape[1]
    if n <= 1:
        return float(max(n, 1))
    corr = np.corrcoef(usable.to_numpy(), rowvar=False)
    eig = np.linalg.eigvalsh(corr)
    eig = np.clip(eig, 0.0, None)
    denom = float(np.sum(eig**2))
    if denom <= 0:
        return float(n)
    return float(np.sum(eig) ** 2 / denom)


@dataclass(frozen=True)
class DeflatedSharpeResult:
    """A deflated Sharpe with every input it was computed from, so it can be argued with."""

    observed_sharpe_ann: float
    n_obs: int
    n_trials: float
    trial_sharpe_std_ann: float
    expected_max_sharpe_ann: float  # SR*: the best-of-N Sharpe under the null
    skew: float
    kurtosis: float  # non-excess (normal = 3)
    deflated_sharpe: float  # P(true Sharpe > 0) after deflating for N trials
    psr_vs_zero: float  # the same probability with NO deflation (N = 1)

    @property
    def survives(self) -> bool:
        """The conventional 95% bar. Stated as a property so the threshold is in the code
        rather than in a sentence someone can quietly move."""
        return bool(self.deflated_sharpe > 0.95)


def deflated_sharpe_ratio(
    returns: pd.Series,
    trial_sharpes_ann: Sequence[float],
    *,
    n_trials: float | None = None,
    periods_per_year: int = TRADING_DAYS,
) -> DeflatedSharpeResult:
    """Deflate `returns`' Sharpe for the number of configurations that were tried.

    `trial_sharpes_ann` are the ANNUALISED Sharpes of every configuration in the sweep — their
    spread is what sets SR*, so it must be the real grid, not a subset chosen after the fact.
    `n_trials` defaults to `len(trial_sharpes_ann)`; pass `effective_trial_count(...)` to use the
    clustered count instead, and report both.
    """
    r = returns.dropna()
    sharpes = np.asarray(list(trial_sharpes_ann), dtype=float)
    sharpes = sharpes[np.isfinite(sharpes)]
    if sharpes.size < 2:
        raise ValueError(
            f"need >= 2 finite trial Sharpes to estimate their spread, got {sharpes.size} — "
            "a deflated Sharpe from a single trial is just a PSR; call that instead"
        )
    n = n_trials if n_trials is not None else float(sharpes.size)

    observed_ann = annualised_sharpe(r, periods_per_year=periods_per_year)
    sigma_ann = float(np.std(sharpes, ddof=1))
    sr_star_ann = expected_max_sharpe(sigma_ann, n)
    skew, kurt = return_moments(r)

    scale = math.sqrt(periods_per_year)
    common = dict(n_obs=len(r), skew=skew, kurtosis=kurt)
    return DeflatedSharpeResult(
        observed_sharpe_ann=observed_ann,
        n_obs=len(r),
        n_trials=float(n),
        trial_sharpe_std_ann=sigma_ann,
        expected_max_sharpe_ann=sr_star_ann,
        skew=skew,
        kurtosis=kurt,
        deflated_sharpe=psr_from_moments(
            observed_ann / scale, benchmark_period=sr_star_ann / scale, **common
        ),
        psr_vs_zero=psr_from_moments(observed_ann / scale, benchmark_period=0.0, **common),
    )


def probabilistic_sharpe_ratio(
    returns: pd.Series,
    *,
    benchmark_sharpe_ann: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """P(true Sharpe > `benchmark_sharpe_ann`) for a SINGLE strategy — no deflation.

    This is the right statistic for the holdout: the frozen configuration is run there exactly
    once, so N = 1 and there is no best-of-N selection to deflate away. Deflating the holdout
    for the 36 dev trials would double-count the penalty — the trials were paid for on dev.
    """
    r = returns.dropna()
    skew, kurt = return_moments(r)
    scale = math.sqrt(periods_per_year)
    return psr_from_moments(
        annualised_sharpe(r, periods_per_year=periods_per_year) / scale,
        benchmark_period=benchmark_sharpe_ann / scale,
        n_obs=len(r),
        skew=skew,
        kurtosis=kurt,
    )
