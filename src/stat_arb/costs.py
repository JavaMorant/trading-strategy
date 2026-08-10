"""Transaction costs: explicit basis points, charged per leg, on every change in position.

"Net of transaction costs" is the clause that invites *"what did you assume?"*, so the
assumptions are here in one object with a number against each, and the backtest reports gross
AND net so the cost drag is visible rather than buried.

## The model

For every unit of notional that changes hands, on either leg, in either direction:

    cost = notional_traded * (commission_bps + half_spread_bps) / 10_000

A pair trade pays this on four separate fills — two legs in, two legs out — but the fills are
NOT four units of notional. The engine sizes the legs so that `|w_y| + |w_x| = 1` per unit of
capital (`backtest.py`), so entering consumes exactly 1 unit of gross turnover and exiting
consumes 1 more: at the 2.5 bps default a full round trip costs **~5 bps of gross notional**.
That is the number to have ready. (It is 10 bps only if "notional" means one leg, so that gross
is 2 units — which is not how gross is defined anywhere else in this repo. Quoting 10 against
this engine's gross overstates the modelled conservatism by 2x, and an interviewer who does the
turnover arithmetic will find it.) It is still why a signal whose average trade makes 5 bps is
not a strategy.

## Assumptions, stated in the direction they bias the result

  * **commission_bps = 0.5.** Institutional US cash equities, per side, on notional. Retail
    brokers now quote zero commission; using zero would flatter the backtest and would not
    survive contact with a real fee schedule, so we pay it.
  * **half_spread_bps = 2.0.** We cross the spread, so we pay half of it per side. The quoted
    spread on a mega-cap is more like 1-2 bps total (i.e. a 0.5-1.0 bp half-spread), so this
    default is deliberately ~2-4x the pure quoted cost. The excess is standing in for the
    market-impact term the model does NOT have (below). Conservative on purpose: it is much
    easier to defend a strategy that survives an overestimate.
  * **No market impact term.** Impact is a function of order size against ADV and this backtest
    has no notion of size. At a few hundred thousand dollars in mega-caps that is roughly
    right; at $500m it is nonsense. The claim is "small relative to ADV", not "impact-free".
  * **No borrow / financing.** Half the book is short. General-collateral borrow on US
    mega-caps runs ~25-50 bps a year, partly offset by the rebate on short proceeds. It is a
    HOLDING cost, not a transaction cost, so it is out of scope for this module — but it is a
    real ~0.3%/yr headwind that is excluded, not zero. Say "excluded", never "included".
  * **No fill uncertainty.** Every signalled trade is assumed to fill in full at the modelled
    price. Nothing here models a partial fill, a halt, or an unborrowable name.
  * **Costs land on the first bar the position is held**, i.e. the bar whose return the trade
    is put on for. One bar either way is immaterial to the total and this keeps the ledger's
    arithmetic checkable by hand.

## Sensitivity is the real answer

The honest response to "what if costs are double?" is a number, not a shrug: re-run with
`CostModel(commission_bps=1.0, half_spread_bps=4.0)` and report what happens to the Sharpe. A
strategy whose edge dies at 2x costs is a cost-model bet, not an alpha.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

BPS = 10_000.0


@dataclass(frozen=True)
class CostModel:
    """Per-side, per-leg trading costs in basis points of notional traded."""

    commission_bps: float = 0.5
    half_spread_bps: float = 2.0

    def __post_init__(self) -> None:
        if self.commission_bps < 0 or self.half_spread_bps < 0:
            raise ValueError("costs cannot be negative — a rebate model is not this model")

    @property
    def per_side_bps(self) -> float:
        """Cost of trading one unit of notional, one leg, one direction."""
        return self.commission_bps + self.half_spread_bps

    @property
    def round_trip_bps(self) -> float:
        """In and out of a single leg."""
        return 2.0 * self.per_side_bps

    @property
    def pair_round_trip_bps(self) -> float:
        """In and out of BOTH legs — one complete pair trade, PER UNIT OF GROSS NOTIONAL.

        This is the number an interviewer is asking for when they ask "what are your costs?",
        and it is 2x the per-side figure, not 4x. Four fills happen, but the engine normalises
        the legs to `|w_y| + |w_x| = 1`, so the two entry fills together move 1 unit of gross
        and the two exit fills move 1 more — 2 units of turnover, charged at `per_side_bps`
        each. Pinned against the engine's own turnover in `test_costs.py`, because deriving it
        from the fill COUNT instead of from the notional is exactly how this doubles.
        """
        return 2.0 * self.per_side_bps

    def on_turnover(self, turnover: pd.Series | float) -> pd.Series | float:
        """Cost, as a fraction of capital, for `turnover` units of notional traded.

        `turnover` is the sum over legs of |change in exposure|, in units of capital — so it is
        already gross and already counts both legs. Never pass a net (long minus short) figure:
        a pair trade nets to roughly zero and would come out free.
        """
        return turnover * (self.per_side_bps / BPS)


ZERO_COSTS = CostModel(commission_bps=0.0, half_spread_bps=0.0)
"""The gross book. Exists so tests can prove costs are the ONLY difference between the two
return series — not as a result anyone is allowed to quote."""
