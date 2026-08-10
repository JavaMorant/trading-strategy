"""Vectorised daily mark-to-market backtest for one pair and for a portfolio of pairs.

Everything here is arithmetic on aligned pandas columns — no event loop, no order book. The
event-driven machinery lives in the state machine in `signals.py`; once the position path is
fixed, the P&L is a dot product, and doing it that way makes each line auditable by hand.

## The accounting, in full

For a pair (y, x) with trailing hedge ratio `beta`, the target exposure DECIDED at the close of
bar t is, per unit of capital allocated to the pair:

    w_y = +1 / (1 + |beta|)          long leg weight
    w_x = -beta / (1 + |beta|)       short leg weight
    exposure_t = target_t * size_t * (w_y, w_x)          |w_y| + |w_x| = 1, so size = gross

That exposure is HELD over bar t+lag (default lag=1 — decided tonight, traded next session),
and the P&L of bar t is the held exposure dotted with that bar's simple returns:

    pnl_t = held_y_t * r_y_t + held_x_t * r_x_t
    cost_t = CostModel.on_turnover(|held_y_t - held_y_{t-1}| + |held_x_t - held_x_{t-1}|)
    net_t = pnl_t - cost_t

## Things this makes true, and things it quietly assumes

  * **"Dollar-neutral" here means hedge-ratio neutral, and those are not the same thing.** The
    legs are sized (1, -beta), so the book is neutral to the factor the regression identified.
    Equal DOLLARS per leg (the literal reading of dollar-neutral) is only the same construction
    when beta = 1; at beta = 0.63 (real XOM/CVX) equal dollars leaves a live directional
    exposure and the "market-neutral" claim is then false. Net dollar exposure here is
    (1 - beta)/(1 + beta) per unit gross — small, signed, and stated rather than claimed away.
  * **A negative beta is not a pair.** If the trailing regression slope turns negative the
    construction goes long (or short) both legs — a levered directional bet wearing a
    market-neutral label. The maths below handles it without complaint, which is exactly why
    it is called out here; pair selection is where it should be filtered, not the P&L line.
  * **Constant-weight rebalancing.** `pnl = w . r` implicitly resets the legs to (w_y, w_x)
    every bar. Real leg weights drift with prices intraday-to-intraday; the drift is ~1% of
    notional a day, so re-balancing it back would cost ~0.1 bp/day (~25 bp/yr) that this model
    does NOT charge. Named, sized, and excluded — not overlooked. The turnover from beta
    itself moving IS charged, because beta enters the exposure directly.
  * **The book is closed at the end.** `final_liquidation=True` charges the exit cost of
    whatever is still open on the last bar. A backtest that ends mid-trade otherwise books the
    unrealised mark for free.
  * **Sums, not compounds.** Daily returns are summed within a trade for the ledger. Over a
    few-day hold the difference is fourth-decimal; the return SERIES is the deliverable and
    compounding decisions belong to the metrics layer.
  * **Excess returns, for free.** A long-short book self-finances: the cash sits in the margin
    account earning the risk-free rate whatever the strategy does, so this P&L is ALREADY an
    excess return over cash and subtracting T-bills again would double-count. That is a real
    difference from a long-only backtest over a 5%-cash-rate window, and it is the answer to
    "is that Sharpe on excess returns?" (Caveat: it assumes the short rebate nets against the
    borrow fee, which `costs.py` documents as excluded.)

## Portfolio construction

Pairs are combined by **inverse trailing volatility of the pair's unit-exposure spread return**
— equal risk contribution, ex ante, re-estimated each bar from a trailing window and shifted one
bar so the weight for today never uses today. Three things to be honest about:

  * **The risk measured is the position's, not the P&L's.** `spread_returns` is what a unit-gross
    long-spread position would have earned on every bar, whether or not the signal was on. Using
    the realised gross P&L instead (the obvious choice) is wrong twice over: flat days deflate a
    quiet pair's measured volatility and therefore INFLATE its 1/sigma weight — paying a pair for
    not trading — and a pair that has been flat for the whole window has a measured vol of exactly
    zero, so it gets no capital on the very bar it finally signals. That deadlock is real; it was
    caught by counting bars where a pair held a position at zero weight.
  * Weights are normalised across the pairs that HAVE a risk estimate, so capital does concentrate
    during warm-up when few pairs qualify. The alternative (fixed 1/N, capital idle when pairs are
    quiet) is one line away and lowers both return and concentration risk.
  * The SAME weights are applied to the gross and net books, so "net = gross - costs" holds
    exactly at the portfolio level. Weights derived from net returns would have the two books
    holding different portfolios, and the cost comparison would mean nothing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

from stat_arb.costs import CostModel
from stat_arb.data import log_prices
from stat_arb.signals import SignalParams, build_signals
from stat_arb.sizing import KellyParams, rolling_fractional_kelly

TRADE_COLUMNS = [
    "pair",
    "direction",
    "entry_date",
    "exit_date",
    "bars_held",
    "entry_z",
    "exit_z",
    "exit_event",
    "gross_return",
    "cost",
    "net_return",
]


@dataclass(eq=False)
class PairBacktest:
    """One pair's book. `eq=False`: these hold DataFrames, whose `==` is elementwise."""

    y_name: str
    x_name: str
    gross_returns: pd.Series
    net_returns: pd.Series
    costs: pd.Series
    turnover: pd.Series
    exposure: pd.DataFrame  # held exposure per leg, per unit of capital
    spread_returns: pd.Series  # unit-gross long-spread return every bar, signal or no signal
    signals: pd.DataFrame
    trades: pd.DataFrame

    @property
    def label(self) -> str:
        return f"{self.y_name}~{self.x_name}"


@dataclass(eq=False)
class PortfolioBacktest:
    """The combined book plus every pair's, so any headline number can be decomposed."""

    gross_returns: pd.Series
    net_returns: pd.Series
    costs: pd.Series
    turnover: pd.Series  # weighted gross notional traded per bar, in units of capital
    weights: pd.DataFrame
    pairs: dict[str, PairBacktest] = field(default_factory=dict)
    trades: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=TRADE_COLUMNS))


def _as_size_series(size: float | pd.Series, index: pd.Index) -> pd.Series:
    if isinstance(size, pd.Series):
        out = size.reindex(index)
    else:
        out = pd.Series(float(size), index=index)
    out = out.astype(float).fillna(0.0)
    if (out < 0).any():
        raise ValueError("size must be >= 0 — a negative size flips the signal silently")
    return out


def _trade_ledger(
    label: str,
    held: pd.Series,
    pnl_gross: pd.Series,
    cost: pd.Series,
    z_held: pd.Series,
    event_held: pd.Series,
    target_held: pd.Series,
) -> pd.DataFrame:
    """One row per completed run of a constant non-zero position.

    Cost attribution runs from the trade's first held bar through the bar AFTER its last, since
    the exit turnover lands on the first flat bar. That never double-counts: the state machine
    always flattens for at least one decision bar between trades (there is no direct -1 -> +1
    flip), so the closing bar belongs to exactly one trade.

    `exit_event` is the signal event on the closing bar — except when there ISN'T one. A
    position also ends when its SIZE goes to zero while the signal still wants it on
    (`rolling_fractional_kelly` floors a negative trailing edge at 0.0), and that exit is
    invisible to the state machine, which recorded a quiet bar. Those rows are labelled
    `size_floor` rather than left blank: on the shipped config they are ~40% of the ledger, so a
    blank there turns "every trade can say why it ended" into a claim about 60% of them, and it
    silently attributes a sizing decision to the signal in every hold-time statistic.
    """
    pos = held.to_numpy()
    n = pos.size
    idx = held.index
    rows: list[dict] = []
    t = 0
    while t < n:
        if pos[t] == 0:
            t += 1
            continue
        start = t
        direction = int(pos[t])
        while t + 1 < n and pos[t + 1] == direction:
            t += 1
        end = t
        close_bar = min(end + 1, n - 1)
        gross = float(pnl_gross.iloc[start : end + 1].sum())
        trade_cost = float(cost.iloc[start : close_bar + 1].sum())
        if end + 1 >= n:
            exit_event = "end_of_sample"
        else:
            exit_event = str(event_held.iloc[end + 1])
            if not exit_event and target_held.iloc[end + 1] != 0:
                # The signal still wanted this position; only the size went to zero.
                exit_event = "size_floor"
        rows.append(
            {
                "pair": label,
                "direction": direction,
                "entry_date": idx[start],
                "exit_date": idx[end],
                "bars_held": end - start + 1,
                "entry_z": float(z_held.iloc[start]),
                "exit_z": float(z_held.iloc[end + 1]) if end + 1 < n else float("nan"),
                "exit_event": exit_event,
                "gross_return": gross,
                "cost": trade_cost,
                "net_return": gross - trade_cost,
            }
        )
        t = end + 1
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)


def backtest_pair(
    prices: pd.DataFrame,
    y: str,
    x: str,
    *,
    window: int = 252,
    params: SignalParams | None = None,
    costs: CostModel | None = None,
    size: float | pd.Series = 1.0,
    lag: int = 1,
    final_liquidation: bool = True,
    trade_from: pd.Timestamp | None = None,
) -> PairBacktest:
    """Daily mark-to-market of one pair, gross and net. See the module docstring for the maths.

    `prices` is a wide panel of RAW (adjusted-close) prices; logs are taken internally for the
    hedge ratio, and P&L uses simple returns. `y` is the dependent leg — the direction matters
    and should come from `cointegration.analyze_both_directions`, not from alphabetical order.

    `trade_from` holds NOTHING before that date, while still running the estimators over the
    earlier bars. It exists for the walk-forward, where each block is handed a slice whose first
    bars are formation/warm-up: those bars must feed the rolling hedge, the volatility estimate
    and the Kelly window, but a position opened in them and carried into the block would be a
    position taken on a pair that was not selected until the end of that formation window —
    selection lookahead, even though every estimator is trailing-only.

    The mask lands on the DECIDED exposure, which is one bar earlier than the obvious place and
    is the difference between the invariant holding and merely being asserted. Masking the HELD
    exposure leaves the bar at `trade_from` holding `decided[t0 - 1]` — decided on the last
    formation bar, before the pair was selected. On the shipped panel that silently opened 4 of
    20 blocks already in a position. Masking `decided` means the block's first live position is
    decided on its first live bar, held on the second, and pays full entry cost there.
    """
    params = params or SignalParams()
    costs = costs or CostModel()
    for leg in (y, x):
        if leg not in prices.columns:
            raise KeyError(f"{leg!r} is not a column of the price panel")
    if y == x:
        raise ValueError("a pair needs two different legs")

    px = prices[[y, x]].astype(float)
    logged = log_prices(px)  # raises DataError on non-positive prices
    sig = build_signals(logged[y], logged[x], window=window, params=params, lag=lag)

    # Leg weights per unit of gross exposure: (1, -beta) normalised so |w_y| + |w_x| = 1.
    gross_norm = 1.0 + sig["beta"].abs()
    w_y = 1.0 / gross_norm
    w_x = -sig["beta"] / gross_norm

    size_vec = _as_size_series(size, sig.index)
    decided = pd.DataFrame(
        {y: sig["target"] * size_vec * w_y, x: sig["target"] * size_vec * w_x}
    ).fillna(0.0)

    # The UNSIZED decision, carried alongside the sized one so the ledger can tell "the signal
    # closed this" apart from "Kelly sized it to zero while the signal was still on".
    decided_target = sig["target"].astype(float).fillna(0.0)

    # The mask lands on the DECIDED exposure, not on the held one. Masking `held` would leave
    # the bar AT `trade_from` holding `decided[t0 - 1]` — the position decided on the last bar
    # of the formation window, i.e. the exact selection lookahead `trade_from` exists to stop.
    if trade_from is not None:
        cutoff = pd.Timestamp(trade_from)
        decided.loc[decided.index < cutoff] = 0.0
        decided_target.loc[decided_target.index < cutoff] = 0.0

    # Decided at the close of t, held over bar t+lag.
    held = decided.shift(lag).fillna(0.0)
    rets = px.pct_change().fillna(0.0)
    pnl_gross = (held * rets).sum(axis=1)

    # What a unit-gross LONG-spread position would have earned every bar, signal or no signal.
    # This is the pair's risk as an instrument, and it is what the portfolio weights on — see
    # the module docstring for why realised P&L is the wrong denominator for risk parity.
    unit_legs = pd.DataFrame({y: w_y, x: w_x}).shift(lag)
    spread_returns = (unit_legs * rets).sum(axis=1, skipna=False)

    delta = held - held.shift(1).fillna(0.0)
    turnover = delta.abs().sum(axis=1)
    if final_liquidation and len(turnover):
        # Close the book on the last bar: you do not get to keep an open mark for free.
        turnover.iloc[-1] += float(held.iloc[-1].abs().sum())
    cost = costs.on_turnover(turnover)
    pnl_net = pnl_gross - cost

    label = f"{y}~{x}"
    # w_y is strictly positive, so the sign of the y-leg exposure IS the spread direction —
    # which keeps trade runs intact even when Kelly resizes the position day to day.
    trades = _trade_ledger(
        label,
        np.sign(held[y]),
        pnl_gross,
        cost,
        sig["z"].shift(lag),
        sig["event"].shift(lag).fillna(""),
        decided_target.shift(lag).fillna(0.0),
    )
    return PairBacktest(
        y_name=y,
        x_name=x,
        gross_returns=pnl_gross.rename("gross"),
        net_returns=pnl_net.rename("net"),
        costs=cost.rename("cost"),
        turnover=turnover.rename("turnover"),
        exposure=held,
        spread_returns=spread_returns.rename("spread_return"),
        signals=sig,
        trades=trades,
    )


def kelly_sized_pair(
    prices: pd.DataFrame,
    y: str,
    x: str,
    *,
    kelly: KellyParams | None = None,
    **kwargs,
) -> PairBacktest:
    """Two-pass fractional-Kelly sizing: measure the pair at unit exposure, then size it.

    Pass 1 runs the pair at `size=1.0` to produce its own NET return series. Pass 2 re-runs it
    with a size re-estimated every bar from a trailing window of those returns
    (`sizing.rolling_fractional_kelly`, shifted one bar so today's bet never sees today).

    Two passes rather than one because Kelly needs the strategy's realised edge and variance,
    and the only honest source for those is the strategy itself — measured before it is levered.
    Net (not gross) returns feed the estimate: the edge that matters is the one after costs.
    Sizing scales P&L and costs identically, so the unit-size series is a valid unit of account.

    `trade_from` is deliberately dropped from the MEASUREMENT pass: pass 1 exists to produce the
    return history Kelly sizes off, and a pass 1 that holds nothing before the block opens has
    no history to offer, so every size would come out zero and the strategy would never trade.
    Pass 2 keeps the mask. The consequence to state rather than bury: the size applied on the
    block's first live bar is estimated from the formation period of a pair that was selected
    using that same period. The signal is unaffected (it is trailing-only); this is a
    second-order effect on position SIZE, and it is the standard formation/trading split.
    """
    kelly = kelly or KellyParams()
    if "size" in kwargs:
        raise TypeError("kelly_sized_pair computes `size` itself — pass KellyParams instead")
    measurement = {k: v for k, v in kwargs.items() if k != "trade_from"}
    unit = backtest_pair(prices, y, x, size=1.0, **measurement)
    size = rolling_fractional_kelly(unit.net_returns, kelly)
    return backtest_pair(prices, y, x, size=size, **kwargs)


def inverse_vol_weights(
    risk: pd.DataFrame, *, vol_window: int = 63, min_periods: int = 21
) -> pd.DataFrame:
    """Equal-risk weights: 1/sigma per pair, normalised across the pairs that have an estimate.

    `risk` should be the pairs' unit-exposure SPREAD returns, not their realised P&L — see the
    module docstring for the two ways realised P&L gets this backwards.

    `.shift(1)` is the whole no-lookahead story here — the weight applied to bar t is built from
    returns up to t-1. Rows where no pair has an estimate get all-zero weights (no book), which
    is the correct behaviour during warm-up rather than a silent equal-weight fallback.
    """
    vol = risk.rolling(vol_window, min_periods=min_periods).std(ddof=1).shift(1)
    inv = (1.0 / vol.where(vol > 0)).replace([np.inf, -np.inf], np.nan)
    total = inv.sum(axis=1, skipna=True)
    weights = inv.div(total.where(total > 0), axis=0)
    return weights.fillna(0.0)


def backtest_portfolio(
    prices: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    *,
    kelly: KellyParams | None = None,
    vol_window: int = 63,
    vol_min_periods: int = 21,
    **kwargs,
) -> PortfolioBacktest:
    """Equal-risk portfolio across pairs. `kelly=None` sizes every pair at unit exposure.

    Weights come from the pairs' unit-exposure SPREAD returns and are applied unchanged to both
    books, so `net = gross - costs` survives aggregation exactly (see module docstring).
    """
    if not pairs:
        raise ValueError("no pairs to trade")
    results: dict[str, PairBacktest] = {}
    for y, x in pairs:
        res = (
            backtest_pair(prices, y, x, **kwargs)
            if kelly is None
            else kelly_sized_pair(prices, y, x, kelly=kelly, **kwargs)
        )
        if res.label in results:
            raise ValueError(f"duplicate pair {res.label}")
        results[res.label] = res

    gross = pd.DataFrame({k: v.gross_returns for k, v in results.items()})
    net = pd.DataFrame({k: v.net_returns for k, v in results.items()})
    cost = pd.DataFrame({k: v.costs for k, v in results.items()})
    turn = pd.DataFrame({k: v.turnover for k, v in results.items()})
    risk = pd.DataFrame({k: v.spread_returns for k, v in results.items()})
    weights = inverse_vol_weights(risk, vol_window=vol_window, min_periods=vol_min_periods)

    trades = [v.trades for v in results.values() if len(v.trades)]
    ledger = (
        pd.concat(trades, ignore_index=True).sort_values(["entry_date", "pair"], kind="stable")
        if trades
        else pd.DataFrame(columns=TRADE_COLUMNS)
    )
    return PortfolioBacktest(
        gross_returns=(weights * gross).sum(axis=1).rename("gross"),
        net_returns=(weights * net).sum(axis=1).rename("net"),
        costs=(weights * cost).sum(axis=1).rename("cost"),
        # Weighted the same way as everything else, so `costs == turnover * per_side_bps/1e4`
        # survives aggregation exactly — pinned as a test, because a turnover figure that does
        # not reconcile to the cost figure is a turnover figure nobody should quote.
        turnover=(weights * turn).sum(axis=1).rename("turnover"),
        weights=weights,
        pairs=results,
        trades=ledger.reset_index(drop=True),
    )
