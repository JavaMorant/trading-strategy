"""Position sizing: fractional, capped Kelly on an edge estimated from the formation window.

## The formula actually used

For a strategy with per-period mean return `mu` and variance `sigma^2`, the log-growth rate of
betting a fraction `f` of capital is approximately

    g(f) = f*mu - f^2*sigma^2/2

which is maximised at the **Kelly fraction** `f* = mu / sigma^2`, giving `g(f*) = mu^2/(2*sigma^2)`
— i.e. half the squared Sharpe ratio per period. `mu` and `sigma` are estimated on a trailing
formation window of the strategy's OWN unit-exposure returns, never on the window being traded
(`rolling_fractional_kelly` shifts by one bar to guarantee it).

Two facts worth being able to state cold:
  * At full Kelly the strategy's volatility equals its Sharpe ratio. A Sharpe-1 strategy run at
    full Kelly is a 100%-annual-vol product. That sentence alone ends most Kelly arguments.
  * At fraction `c` of Kelly the growth rate is `(2c - c^2)` of the maximum. Half Kelly keeps
    **75% of the growth for half the volatility**; quarter Kelly keeps ~44% for a quarter of it.
    That trade is why nobody sane runs full Kelly, and it is pinned in the tests.

## Interview traps this module is built to survive

  * **Full Kelly is uninvestable, and the drawdown argument is the weaker half of why.** Full
    Kelly on a continuous process has a ~1-in-2 chance of a 50% drawdown at some point; no
    allocator funds that. But the real reason is *estimation error*: `f* = mu/sigma^2` is
    linear in the single hardest quantity in finance to estimate. Overstate `mu` by 2x and you
    bet 2x Kelly, where the growth rate is NEGATIVE (`g(2f*) = 0`, and worse beyond it). Kelly
    is derived for KNOWN moments; we have noisy estimates, so the fraction absorbs the
    estimation error, not just the psychology.
  * **A negative estimated edge means don't trade, not trade backwards.** `f*` goes negative
    when the formation window lost money. Flipping the sign would be fitting the noise — the
    signal's direction comes from the cointegration model, not from last year's P&L. We floor
    the size at zero.
  * **The cap binds before Kelly does, and that is fine.** `max_leverage` caps gross exposure
    per pair. On a mean-reverting spread with a high Sharpe, `f*` routinely comes out at 5-20x;
    honest, and completely unfundable. When the cap binds, the reported size is the cap and the
    strategy is no longer "Kelly-sized" in any meaningful sense — `kelly_fraction()` is exposed
    separately so the raw number can be inspected rather than hidden behind the clip.
  * **Estimating on all days, not just in-position days.** Both `mu` and `sigma^2` scale with
    time-in-market, so their ratio is roughly invariant to how many flat days sit in the window.
    Using all days keeps `f` interpretable as "fraction of capital allocated to this pair".
  * **Kelly is a long-run-growth criterion, not a risk limit.** It optimises terminal log
    wealth for a single repeated bet. It says nothing about drawdown tolerance, correlation to
    other pairs, or a margin call in between. Portfolio-level risk is handled by the
    equal-risk weighting in `backtest.py`, not here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class KellyParams:
    """Fractional-Kelly configuration. Defaults are deliberately timid."""

    fraction: float = 0.25  # quarter Kelly
    max_leverage: float = 1.0  # cap on gross exposure per pair, in units of capital
    lookback: int = 252  # formation window for the mu/sigma estimate, in bars
    min_periods: int = 126  # refuse to size off less than this much history

    def __post_init__(self) -> None:
        if not 0.0 < self.fraction <= 1.0:
            raise ValueError(f"fraction must be in (0, 1], got {self.fraction}")
        if self.max_leverage <= 0:
            raise ValueError(f"max_leverage must be > 0, got {self.max_leverage}")
        if self.lookback < 30:
            raise ValueError(f"lookback must be >= 30 bars, got {self.lookback}")
        if not 0 < self.min_periods <= self.lookback:
            raise ValueError("min_periods must be in (0, lookback]")


def growth_rate(f: float, mu: float, var: float) -> float:
    """Approximate per-period log-growth of betting fraction `f`: f*mu - f^2*var/2.

    Exposed (rather than inlined) because it is the thing the fractional-Kelly argument is
    *about*, and because a test that pins "half Kelly = 75% of the growth" is worth more than a
    comment claiming it.
    """
    return float(f * mu - 0.5 * f * f * var)


def kelly_fraction(returns: pd.Series | np.ndarray, *, min_periods: int = 30) -> float:
    """Raw, uncapped Kelly fraction `mu / sigma^2` from a per-period return series.

    Returns NaN if there is not enough data or the variance is degenerate — NaN, not zero, so a
    caller cannot confuse "no estimate" with "estimated no edge".
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if r.size < min_periods:
        return float("nan")
    var = float(np.var(r, ddof=1))
    if not np.isfinite(var) or var <= 0.0:
        return float("nan")
    return float(np.mean(r) / var)


def fractional_kelly(returns: pd.Series | np.ndarray, params: KellyParams | None = None) -> float:
    """Tradeable size: `fraction * kelly_fraction`, floored at 0 and capped at `max_leverage`.

    Floored at zero because a negative historical edge is a reason not to trade the pair, not a
    reason to trade it inverted (see module docstring). Returns 0.0 when there is no estimate.
    """
    params = params or KellyParams()
    raw = kelly_fraction(returns, min_periods=params.min_periods)
    if not np.isfinite(raw):
        return 0.0
    return float(np.clip(params.fraction * raw, 0.0, params.max_leverage))


def rolling_fractional_kelly(
    returns: pd.Series, params: KellyParams | None = None
) -> pd.Series:
    """Fractional Kelly re-estimated every bar on a TRAILING window, shifted by one bar.

    The size used on bar t is estimated from bars [t-lookback, t-1]: the window that sets the
    bet may never contain the bar the bet is placed on. Vectorised equivalent of calling
    `fractional_kelly` on `returns.iloc[t-lookback:t]` for every t — pinned against exactly that
    loop in the tests, because "vectorised" is where off-by-one lookahead hides.
    """
    params = params or KellyParams()
    if not isinstance(returns, pd.Series):
        raise TypeError("rolling_fractional_kelly expects a pandas Series")
    roll = returns.rolling(params.lookback, min_periods=params.min_periods)
    mu = roll.mean().shift(1)
    var = roll.var(ddof=1).shift(1)
    raw = mu / var.where(var > 0)
    size = (params.fraction * raw).clip(lower=0.0, upper=params.max_leverage)
    return size.where(np.isfinite(size), 0.0).rename("size")
