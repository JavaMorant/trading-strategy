"""Spread z-score signals: rolling hedge ratio, entry/exit/stop state machine, execution lag.

The signal is the z-score of the cointegrating residual. Rich spread (z high) => short the
spread; cheap spread (z low) => long it; flatten as it reverts to zero; bail out if it keeps
going.

Interview traps this module is built to survive:

  * **The hedge ratio is the lookahead.** Fitting one beta on the whole sample and trading it
    from day one is the classic silent cheat: every trade in 2021 is hedged with a ratio that
    used 2026 data. Here beta, alpha and the residual sigma are re-fitted on a trailing
    `window` that ends at t-1 and are applied to the prices at t, so the residual at t is an
    honest OUT-OF-SAMPLE residual, not one the fit was allowed to see. Pinned by
    `test_future_prices_cannot_change_past_signals`.
  * **The z-score's mean and sigma are the second lookahead.** Standardising with the
    full-sample mean/std of the spread is the same crime one level down. Both come from the
    same trailing window as beta (and the mean is exactly zero there by OLS construction, so
    z = residual / sigma).
  * **Signal at close, position NEXT bar.** z_t is computed from the close at t, so a position
    decided at t cannot be earning the move INTO that close. `positions_from_targets` shifts
    the decision forward by `lag` bars (default 1). Note the direction of the error if you
    forget: for a CONTRARIAN signal, same-bar execution back-tests *worse* (you eat the move
    that created the signal), and for a momentum signal it back-tests better. Either way the
    number is fiction; `lag=0` exists only so a test can show the difference.
  * **A stop that re-enters next bar is not a stop.** After a hard stop or a time stop the
    pair is disarmed and cannot be re-entered until the spread has come back inside `z_exit`
    at least once. Without this, a blown-out spread is re-bought every single bar all the way
    down, which is how a "risk control" turns into a martingale.
  * **A missing z is not permission to hold.** If the z-score is NaN (warm-up, or a degenerate
    window) the target is flat. Unknown state => no position, never "carry on".
  * **The time stop is a model-falsification test, not impatience.** After ~3 half-lives an OU
    spread should have decayed ~87.5% of its shock. If it hasn't, the mean-reversion model is
    wrong about this pair right now — the trade is not merely early. See
    `time_stop_from_half_life`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalParams:
    """Entry/exit/stop thresholds, in units of the spread's rolling standard deviation.

    Defaults are the textbook pairs settings (enter 2 sigma, exit 0.5 sigma, stop 4 sigma) and
    are deliberately NOT tuned here — tuning happens once, in the walk-forward grid, and every
    combination tried is counted towards the deflated Sharpe's trial count.
    """

    z_entry: float = 2.0
    z_exit: float = 0.5
    z_stop: float = 4.0
    max_holding_days: int | None = None  # None = no time stop

    def __post_init__(self) -> None:
        if not (0.0 <= self.z_exit < self.z_entry < self.z_stop):
            raise ValueError(
                "thresholds must satisfy 0 <= z_exit < z_entry < z_stop, got "
                f"exit={self.z_exit}, entry={self.z_entry}, stop={self.z_stop}"
            )
        if self.max_holding_days is not None and self.max_holding_days < 1:
            raise ValueError(f"max_holding_days must be >= 1 or None, got {self.max_holding_days}")


def time_stop_from_half_life(hl: float, *, multiple: float = 3.0) -> int | None:
    """Holding-period cap in bars, as a multiple of the spread's mean-reversion half-life.

    Three half-lives is ~87.5% of the shock decayed under the OU model this whole strategy
    rests on. A spread still wide after that is evidence the model is wrong about the pair
    (regime change, a corporate action, one leg re-rating) rather than evidence of patience
    being rewarded. Returns None for a non-finite half-life — no model, no model-based stop.
    """
    if not np.isfinite(hl) or hl <= 0:
        return None
    return max(1, int(math.ceil(multiple * float(hl))))


def rolling_hedge(y_log: pd.Series, x_log: pd.Series, *, window: int = 252) -> pd.DataFrame:
    """Trailing-window OLS hedge ratio and the standardised residual it implies.

    For every bar t, beta/alpha/sigma come from the `window` bars ending at **t-1** and are
    then applied to the prices at t:

        spread_t = y_t - alpha_{t-1} - beta_{t-1} * x_t
        z_t      = spread_t / sigma_{t-1}

    So the residual at t is genuinely out-of-sample with respect to the fit — the parameters
    were never allowed to see the bar they are judging. (Fitting through t inclusive would not
    be lookahead either, but it shrinks an extreme residual towards its own regression line and
    quietly suppresses exactly the signals you want; the shift avoids arguing about it.)

    Inputs are LOG prices, so beta is a return ratio (a 1% move in x maps to beta% in y) and is
    scale-free — see `data.log_prices` for why that matters over a multi-year sample.

    The first `window` rows are NaN by construction (`min_periods=window`): a hedge ratio fitted
    on 30 points of a 252-point window is not the estimator being claimed, so it is not served
    at all rather than served weak.
    """
    if not isinstance(y_log, pd.Series) or not isinstance(x_log, pd.Series):
        raise TypeError("rolling_hedge expects pandas Series (an index is load-bearing here)")
    if not y_log.index.equals(x_log.index):
        raise ValueError("y and x must share an index — align the panel before calling")
    if window < 30:
        raise ValueError(f"window must be >= 30 to fit a hedge ratio, got {window}")
    if len(y_log) <= window:
        raise ValueError(f"need more than window={window} observations, got {len(y_log)}")

    roll_y = y_log.rolling(window, min_periods=window)
    roll_x = x_log.rolling(window, min_periods=window)
    mean_y, mean_x = roll_y.mean(), roll_x.mean()
    var_y, var_x = roll_y.var(ddof=1), roll_x.var(ddof=1)
    cov = y_log.rolling(window, min_periods=window).cov(x_log, ddof=1)

    beta_w = cov / var_x.where(var_x > 0)
    alpha_w = mean_y - beta_w * mean_x
    # Residual variance without re-running the regression: the OLS identity
    # SSR/(n-1) = var(y) - cov^2/var(x) = var(y) - beta*cov. Rescaled by (n-1)/(n-2) for the
    # two estimated parameters — a 0.4% correction at window=252, included because it costs
    # nothing and "which degrees of freedom?" is a fair question.
    resid_var_w = (var_y - beta_w * cov) * ((window - 1) / (window - 2))
    sigma_w = np.sqrt(resid_var_w.where(resid_var_w > 0))

    beta, alpha, sigma = beta_w.shift(1), alpha_w.shift(1), sigma_w.shift(1)
    spread = y_log - alpha - beta * x_log
    z = spread / sigma
    z = z.where(np.isfinite(z))  # a degenerate window yields no signal, not an infinite one
    return pd.DataFrame(
        {"beta": beta, "alpha": alpha, "sigma": sigma, "spread": spread, "z": z}
    )


def generate_targets(z: pd.Series, params: SignalParams) -> pd.DataFrame:
    """Path-dependent entry/exit/stop state machine over the z-score.

    Returns a frame indexed like `z` with:
      * `target` — the position DECIDED at that bar's close, in {-1, 0, +1} on the spread
        (+1 = long the spread = long y, short beta*x). This is not yet a tradeable position;
        pass it through `positions_from_targets` to apply the execution lag.
      * `event`  — what happened at that bar: "entry", "exit", "stop", "time_stop",
        "flat_no_signal", or "" for a quiet bar. Carried into the trade ledger, but note it
        explains only the exits this state machine causes: a position can also end because its
        SIZE went to zero (Kelly floors a negative trailing edge) on a bar the signal thought
        was quiet. `backtest.py` labels those `size_floor` — the ledger, not this column, is
        where "every trade can say why it ended" is made true.

    Rules, in priority order while in a position:
      1. |z| >= z_stop        -> hard stop. The spread is diverging, not reverting.
      2. |z| <= z_exit        -> take profit / flatten near the mean.
      3. bars held >= max_holding_days -> time stop (see `time_stop_from_half_life`).
    Then, if flat and armed: enter short at z >= z_entry, long at z <= -z_entry.

    After a stop or a time stop the pair is DISARMED and cannot re-enter until |z| has come
    back inside z_exit. That single flag is the difference between a stop-loss and a martingale.
    """
    if not isinstance(z, pd.Series):
        raise TypeError("generate_targets expects a pandas Series of z-scores")
    zs = np.asarray(z, dtype=float)
    n = zs.size
    target = np.zeros(n, dtype=np.int8)
    event = np.full(n, "", dtype=object)

    state = 0  # current decided position on the spread
    held = 0  # bars since entry, in decision time
    armed = True  # False after a stop/time stop until the spread comes back inside z_exit

    for t in range(n):
        zt = zs[t]
        if not np.isfinite(zt):
            # Warm-up or a degenerate window. Unknown state is flat, never "hold".
            if state != 0:
                event[t] = "flat_no_signal"
            state, held = 0, 0
            continue

        if state != 0:
            held += 1
            if abs(zt) >= params.z_stop:
                state, held, armed, event[t] = 0, 0, False, "stop"
            elif abs(zt) <= params.z_exit:
                state, held, armed, event[t] = 0, 0, True, "exit"
            elif params.max_holding_days is not None and held >= params.max_holding_days:
                state, held, armed, event[t] = 0, 0, False, "time_stop"
            # Whether it exited or not, no re-entry on the same bar: a stop followed by an
            # instant re-entry is not a stop.
            target[t] = state
            continue

        if not armed:
            if abs(zt) <= params.z_exit:
                armed = True  # re-armed, but entry needs |z| >= z_entry > z_exit, so not today
            continue

        if params.z_entry <= zt < params.z_stop:
            state, held, event[t] = -1, 0, "entry"  # spread rich -> short it
        elif -params.z_stop < zt <= -params.z_entry:
            state, held, event[t] = 1, 0, "entry"  # spread cheap -> long it
        # z beyond z_stop with no position: do not catch a falling knife. Stay flat, and note
        # that `armed` is untouched, so an already-armed pair can enter as soon as it comes back
        # inside the stop band.
        target[t] = state

    return pd.DataFrame({"target": target, "event": event}, index=z.index)


def positions_from_targets(targets: pd.Series, *, lag: int = 1) -> pd.Series:
    """Apply the execution lag: a position decided at the close of bar t is HELD over bar t+lag.

    `lag=1` (default) is the honest daily convention — decide on tonight's close, trade at the
    next session, earn that session's move. `lag=0` means the position decided from the close at
    t also earns the move into that close, which is lookahead; it is reachable only so a test can
    quantify what the cheat is worth.
    """
    if lag < 0:
        raise ValueError(f"lag must be >= 0, got {lag}")
    return targets.shift(lag).fillna(0).astype(np.int8)


def build_signals(
    y_log: pd.Series,
    x_log: pd.Series,
    *,
    window: int = 252,
    params: SignalParams | None = None,
    lag: int = 1,
) -> pd.DataFrame:
    """Rolling hedge -> z -> state machine -> lagged position, in one frame.

    Columns: beta, alpha, sigma, spread, z, target, event, position. `position` is the only
    column the backtest is allowed to trade on; everything else is diagnostics for the writeup.
    """
    params = params or SignalParams()
    hedge = rolling_hedge(y_log, x_log, window=window)
    decided = generate_targets(hedge["z"], params)
    out = hedge.join(decided)
    out["position"] = positions_from_targets(out["target"], lag=lag)
    return out
