"""Pinned tests for the signal layer.

The properties worth pinning are the ones whose failure is invisible in a P&L chart: a hedge
ratio that saw the future, a z-score standardised on the full sample, a position that earns the
move that generated it, and a "stop" that re-enters the next bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stat_arb.signals import (
    SignalParams,
    build_signals,
    generate_targets,
    positions_from_targets,
    rolling_hedge,
    time_stop_from_half_life,
)


def _index(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2019-01-01", periods=n, name="Date")


def _cointegrated_logs(n=800, beta=0.8, alpha=0.5, rho=0.9, seed=0):
    """Log-price legs whose residual is a mean-reverting AR(1) — a tradeable pair by
    construction, so the signal layer has something real to find."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, 0.01, size=n)) + 4.0
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = rho * spread[t - 1] + rng.normal(0, 0.01)
    y = alpha + beta * x + spread
    idx = _index(n)
    return pd.Series(y, index=idx, name="Y"), pd.Series(x, index=idx, name="X")


def _z(values) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=float), index=_index(len(values)))


# --------------------------------------------------------------------------------------
# SignalParams
# --------------------------------------------------------------------------------------


def test_params_reject_incoherent_thresholds():
    with pytest.raises(ValueError, match="z_exit < z_entry < z_stop"):
        SignalParams(z_entry=2.0, z_exit=2.5, z_stop=4.0)
    with pytest.raises(ValueError, match="z_exit < z_entry < z_stop"):
        SignalParams(z_entry=4.0, z_exit=0.5, z_stop=2.0)
    with pytest.raises(ValueError, match="max_holding_days"):
        SignalParams(max_holding_days=0)


def test_time_stop_from_half_life():
    assert time_stop_from_half_life(12.4) == 38  # ceil(3 * 12.4)
    assert time_stop_from_half_life(12.4, multiple=2.0) == 25
    # No model => no model-based stop. A NaN half-life must not silently become "hold forever"
    # OR "exit tomorrow"; the caller has to decide.
    assert time_stop_from_half_life(float("nan")) is None
    assert time_stop_from_half_life(-3.0) is None


# --------------------------------------------------------------------------------------
# rolling_hedge — the no-lookahead core
# --------------------------------------------------------------------------------------


def test_rolling_hedge_recovers_the_true_beta():
    y, x = _cointegrated_logs(beta=0.8)
    hedge = rolling_hedge(y, x, window=252)
    # Tolerance is 0.1, not 0.01, and that is the honest number: a 252-point regression of one
    # random walk on another is a NOISY estimator even when the true beta is constant. Rolling
    # hedge-ratio instability is a real property of pairs trading, not a defect of this code —
    # the dispersion assertion below pins that it exists rather than pretending it away.
    beta = hedge["beta"].dropna()
    assert beta.mean() == pytest.approx(0.8, abs=0.1)
    assert beta.std() > 0.01, "a suspiciously stable rolling beta would mean the fit is not rolling"
    # Warm-up is NaN, not a half-fitted estimate: window rows of NaN, then the shift adds none
    # (the shift consumes the row the window would otherwise have filled).
    assert hedge["beta"].iloc[:252].isna().all()
    assert hedge["beta"].iloc[252:].notna().all()


def test_rolling_hedge_matches_an_explicit_per_bar_ols_fit():
    """The vectorised rolling regression must equal the loop it replaces — including the fact
    that the window for bar t ENDS at t-1. This is where an off-by-one lookahead would live."""
    y, x = _cointegrated_logs(n=400, seed=3)
    window = 100
    hedge = rolling_hedge(y, x, window=window)
    for t in (150, 275, 399):
        past_y = y.iloc[t - window : t].to_numpy()  # ends at t-1, exclusive of t
        past_x = x.iloc[t - window : t].to_numpy()
        beta_hat, alpha_hat = np.polyfit(past_x, past_y, 1)
        assert hedge["beta"].iloc[t] == pytest.approx(beta_hat, rel=1e-10)
        assert hedge["alpha"].iloc[t] == pytest.approx(alpha_hat, rel=1e-10)
        # ...and the residual at t uses the price at t against those past parameters.
        expected = y.iloc[t] - alpha_hat - beta_hat * x.iloc[t]
        assert hedge["spread"].iloc[t] == pytest.approx(expected, rel=1e-10)


def test_zscore_is_standardised_on_the_trailing_window_only():
    y, x = _cointegrated_logs(n=500, seed=4)
    window = 120
    hedge = rolling_hedge(y, x, window=window)
    t = 400
    past_y, past_x = y.iloc[t - window : t].to_numpy(), x.iloc[t - window : t].to_numpy()
    beta_hat, alpha_hat = np.polyfit(past_x, past_y, 1)
    resid = past_y - alpha_hat - beta_hat * past_x
    sigma = float(np.sqrt(np.sum(resid**2) / (window - 2)))  # SSR/(n-2)
    assert hedge["sigma"].iloc[t] == pytest.approx(sigma, rel=1e-9)
    assert hedge["z"].iloc[t] == pytest.approx(hedge["spread"].iloc[t] / sigma, rel=1e-10)


def test_future_prices_cannot_change_past_signals():
    """THE test. Take a pair, then rewrite everything after bar k — a crash, a takeover, a
    re-rating. Every signal at or before k must be bit-identical. If any estimator (beta, the
    z-score's sigma, the state machine) touched the whole series, this fails."""
    y, x = _cointegrated_logs(n=700, seed=5)
    k = 500
    y2, x2 = y.copy(), x.copy()
    y2.iloc[k + 1 :] += 0.9  # +150% shock in log space
    x2.iloc[k + 1 :] *= 0.4

    base = build_signals(y, x, window=252)
    mutated = build_signals(y2, x2, window=252)
    cols = ["beta", "alpha", "sigma", "spread", "z", "target", "position"]
    pd.testing.assert_frame_equal(base[cols].iloc[: k + 1], mutated[cols].iloc[: k + 1])
    # And the mutation genuinely bites afterwards, so the assertion above is not vacuous.
    assert not np.allclose(base["z"].iloc[k + 1 :], mutated["z"].iloc[k + 1 :], equal_nan=True)


# --------------------------------------------------------------------------------------
# The execution lag
# --------------------------------------------------------------------------------------


def test_position_is_the_previous_bar_decision():
    targets = pd.Series([0, 1, 1, 0, -1, -1, 0], index=_index(7))
    pos = positions_from_targets(targets, lag=1)
    assert list(pos) == [0, 0, 1, 1, 0, -1, -1]
    assert list(positions_from_targets(targets, lag=2)) == [0, 0, 0, 1, 1, 0, -1]
    # lag=0 is the cheat, reachable only for the comparison test in test_backtest.py.
    assert list(positions_from_targets(targets, lag=0)) == list(targets)


def test_signals_frame_positions_lag_targets_everywhere():
    y, x = _cointegrated_logs(n=600, seed=6)
    sig = build_signals(y, x, window=252)
    assert sig["target"].abs().sum() > 0, "the fixture must actually trade or this proves nothing"
    shifted = sig["target"].shift(1).fillna(0).astype(np.int8)
    pd.testing.assert_series_equal(sig["position"], shifted, check_names=False)


# --------------------------------------------------------------------------------------
# The state machine
# --------------------------------------------------------------------------------------


def test_entry_exit_cycle():
    params = SignalParams(z_entry=2.0, z_exit=0.5, z_stop=4.0)
    z = _z([0.0, 1.5, 2.1, 2.5, 1.0, 0.4, 0.2, -2.5, -1.0, -0.1])
    out = generate_targets(z, params)
    #        z:  0.0  1.5  2.1  2.5  1.0  0.4  0.2 -2.5 -1.0 -0.1
    assert list(out["target"]) == [0, 0, -1, -1, -1, 0, 0, 1, 1, 0]
    assert list(out["event"]) == ["", "", "entry", "", "", "exit", "", "entry", "", "exit"]


def test_hard_stop_fires_and_then_blocks_re_entry_until_the_spread_comes_back():
    """A stop that re-enters on the next bar is not a stop — it is a martingale with paperwork.
    After the stop at z=4.2 the pair stays flat through z=3.0 and z=2.5 (both above z_entry),
    and only re-arms once the spread has been back inside z_exit."""
    params = SignalParams(z_entry=2.0, z_exit=0.5, z_stop=4.0)
    z = _z([2.5, 3.0, 4.2, 3.0, 2.5, 0.3, 2.5])
    out = generate_targets(z, params)
    assert list(out["target"]) == [-1, -1, 0, 0, 0, 0, -1]
    assert list(out["event"]) == ["entry", "", "stop", "", "", "", "entry"]


def test_time_stop_fires_and_also_disarms():
    params = SignalParams(z_entry=2.0, z_exit=0.5, z_stop=4.0, max_holding_days=3)
    z = _z([2.5, 2.4, 2.3, 2.2, 2.1, 0.1, 2.5])
    out = generate_targets(z, params)
    # Entry at bar 0; bars 1..3 are held (3 bars) and the stop fires on bar 3.
    assert list(out["target"]) == [-1, -1, -1, 0, 0, 0, -1]
    assert out["event"].iloc[3] == "time_stop"
    # Same disarm rule as the hard stop: bar 4 is still above z_entry and must NOT re-enter.
    assert out["target"].iloc[4] == 0


def test_no_entry_beyond_the_stop_band():
    # A spread that is already through the stop level is not a 5-sigma opportunity, it is a
    # broken relationship. Do not open into it.
    params = SignalParams(z_entry=2.0, z_exit=0.5, z_stop=4.0)
    out = generate_targets(_z([5.0, 4.5, 3.0, 0.2]), params)
    assert list(out["target"]) == [0, 0, -1, 0]


def test_nan_z_forces_flat_and_never_holds():
    params = SignalParams()
    z = _z([2.5, 2.4, np.nan, 2.4, 0.2])
    out = generate_targets(z, params)
    assert list(out["target"]) == [-1, -1, 0, -1, 0]
    assert out["event"].iloc[2] == "flat_no_signal"


def test_positions_only_ever_take_three_values():
    y, x = _cointegrated_logs(n=900, seed=7)
    for entry, exit_, stop in [(1.5, 0.25, 3.0), (2.0, 0.5, 4.0), (2.5, 1.0, 5.0)]:
        sig = build_signals(
            y, x, window=252, params=SignalParams(z_entry=entry, z_exit=exit_, z_stop=stop)
        )
        assert set(np.unique(sig["position"])) <= {-1, 0, 1}
        assert set(np.unique(sig["target"])) <= {-1, 0, 1}


def test_lower_entry_threshold_trades_more():
    """Sanity that the thresholds do what they say: a 1.0-sigma trigger must be in the market
    at least as often as a 3.0-sigma one on the same series."""
    y, x = _cointegrated_logs(n=900, seed=8)
    loose = build_signals(y, x, window=252, params=SignalParams(z_entry=1.0, z_exit=0.25))
    tight = build_signals(y, x, window=252, params=SignalParams(z_entry=3.0, z_exit=0.25))
    assert loose["target"].abs().sum() > tight["target"].abs().sum() > 0


def test_rolling_hedge_input_guards():
    y, x = _cointegrated_logs(n=100)
    with pytest.raises(ValueError, match="window must be >= 30"):
        rolling_hedge(y, x, window=10)
    with pytest.raises(ValueError, match="more than window"):
        rolling_hedge(y, x, window=252)
    with pytest.raises(ValueError, match="share an index"):
        rolling_hedge(y, x.iloc[:-1], window=30)
    with pytest.raises(TypeError):
        rolling_hedge(y.to_numpy(), x.to_numpy(), window=30)
