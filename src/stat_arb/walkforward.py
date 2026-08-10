"""Rolling walk-forward: select pairs on a formation window, trade the block that follows.

This is the layer that turns the in-sample numbers of Phase 2 into an out-of-sample number.
Phase 1 chose its pairs by running the cointegration test over the whole window and then traded
them back over that same window; here the sample is cut into consecutive blocks and, for each
one:

    1. take the `formation` bars ENDING the bar before the block opens;
    2. Engle-Granger every within-sector candidate pair over exactly those bars;
    3. keep the pairs that pass (p-value, I(1) legs, tradeable half-life), best p-value first;
    4. trade only those pairs, only over the block, with the hedge ratio re-fitted bar by bar;
    5. close the book at the end of the block and step forward.

Nothing in step 4 can see past the end of the block, and nothing in steps 1-3 can see into it.

## The protocol that makes the headline number mean something

A walk-forward is not automatically honest — running 36 configurations through it and reporting
the best is in-sample selection wearing out-of-sample clothes. So the sample is split ONCE:

    dev     first ~70% of the evaluated window   -> all 36 configurations run here
    holdout last  ~30%                           -> the winner runs here, ONCE

The headline comes from the holdout. The dev numbers are reported too — labelled as what they
are, the best of 36 tries — and deflated for those 36 tries in `metrics.py`. The holdout is
never used to choose anything, which is the only reason its Sharpe means what it says.
`run.py` owns that protocol; this module owns one configuration over one span of blocks.

## Interview traps this module is built to survive

  * **"Is that Sharpe in-sample or out?"** Out, and here is the mechanism: pairs are re-selected
    every block from a window that ends before the block opens, so a pair that only looks
    cointegrated in hindsight never gets traded on that hindsight. The Phase 2 numbers had this
    exact flaw and said so; this is the fix, not a claim that the flaw was never there.
  * **Blocks must open FLAT.** A position carried in from the formation period is a position
    taken on a pair that had not been selected yet. `trade_from` in `backtest.py` holds nothing
    before the block opens while still letting the estimators warm up on the earlier bars.
  * **Selection is a knob too.** How many pairs you keep, what p-value you demand, and whether
    you require a fast half-life are all parameters — they belong in the trial count, not in a
    "sensible default" chosen after seeing the results. `max_pairs`, `alpha` and the half-life
    bound are frozen in `WalkForwardSpec` BEFORE the sweep; only the four knobs in `GridConfig`
    vary, and those four are what N counts.
  * **The p-values are not corrected for multiplicity, and that is on purpose.** 123 candidate
    pairs at alpha = 0.05 will produce ~6 false positives per block by construction. Bonferroni
    would shrink that but is the wrong instrument here: the walk-forward already re-tests every
    pair every block, so a pair that passed by luck simply fails to be re-selected and stops
    trading. The economic prior (within-sector only) does the rest. What survives all of it is
    what the deflated Sharpe is for.
  * **A block with no cointegrated pair earns exactly zero.** That is the correct answer — no
    signal, no book — and it is why the reported series has flat stretches rather than being
    forced to hold something.
  * **The scan is cached, not re-derived.** Pair selection depends only on (formation length,
    block) and the half-life bound, never on the z-thresholds, so 36 configurations share the
    same ~40 scans. That is an optimisation, not a shortcut: the same scan produces the same
    selection for every configuration that asks for it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from stat_arb.backtest import PortfolioBacktest, backtest_portfolio
from stat_arb.cointegration import analyze_both_directions, is_i1
from stat_arb.costs import CostModel
from stat_arb.data import log_prices
from stat_arb.signals import SignalParams
from stat_arb.sizing import KellyParams
from stat_arb.universe import candidate_pairs

# The knobs that vary across the sweep. Everything else is frozen in WalkForwardSpec, so the
# trial count that goes into the deflated Sharpe is exactly len(default_grid()).
Z_ENTRY_GRID = (1.5, 2.0, 2.5)
# z_exit starts at 0.25, NOT at 0.0, and the reason is a real bug this grid caught — see
# `test_walkforward.py::test_no_grid_configuration_has_a_degenerate_exit_threshold`. The exit
# rule is the band `|z| <= z_exit`, so z_exit = 0.0 fires only when the z-score is EXACTLY zero,
# which never happens on float price data. That arm therefore means "no take-profit at all", and
# it silently disables the re-arm branch too (`if abs(zt) <= z_exit: armed = True`), leaving a
# stopped-out pair dead for the rest of the block. It was in the first committed grid and it WON
# the dev selection — with zero of its 155 trades ever exiting at the mean. A configuration that
# wins because its exit logic cannot fire is not a tuned exit; it is a bug wearing a parameter's
# clothes. Both sweeps are reported in `results/metrics.md`.
Z_EXIT_GRID = (0.25, 0.5, 1.0)
FORMATION_GRID = (126, 252)
HALF_LIFE_FILTER_GRID = (False, True)


@dataclass(frozen=True)
class GridConfig:
    """One point of the parameter sweep — one "trial" in the deflated-Sharpe sense."""

    z_entry: float
    z_exit: float
    formation: int
    half_life_filter: bool
    z_stop: float = 4.0  # fixed across the sweep; a varying stop would multiply N by 3

    def signal_params(self) -> SignalParams:
        return SignalParams(z_entry=self.z_entry, z_exit=self.z_exit, z_stop=self.z_stop)

    @property
    def label(self) -> str:
        hl = "hl" if self.half_life_filter else "--"
        return f"e{self.z_entry:g}/x{self.z_exit:g}/f{self.formation}/{hl}"


def default_grid() -> list[GridConfig]:
    """The committed sweep: 3 x 3 x 2 x 2 = 36 combinations.

    Small on purpose. The brief's 500+ combination sweep was descoped (see PROGRESS.md): a
    bigger grid does not make the strategy better, it makes the deflated Sharpe worse, and a
    grid you can print in a table is one you can defend line by line. Every combination here is
    valid — z_exit < z_entry holds for all nine (entry, exit) pairs, so nothing is silently
    dropped and N is exactly 36.
    """
    return [
        GridConfig(z_entry=e, z_exit=x, formation=f, half_life_filter=h)
        for e in Z_ENTRY_GRID
        for x in Z_EXIT_GRID
        for f in FORMATION_GRID
        for h in HALF_LIFE_FILTER_GRID
    ]


@dataclass(frozen=True)
class WalkForwardSpec:
    """The protocol. Frozen before the sweep runs, and NOT part of the trial count.

    These are choices, not laws — but they are choices made once, up front, and held fixed
    across every configuration, which is what stops them becoming 36 more hidden trials.

      * `test_window` — 63 bars, one quarter. Long enough to take several trades on a spread
        with a two-to-four-week half-life, short enough to re-select pairs before the
        cointegrating relationship has drifted.
      * `warmup` — 126 bars BEFORE the formation window, purely to warm the Kelly and
        volatility estimators (`KellyParams.min_periods` is 126). Without it every block would
        spend its first weeks unsized or unweighted.
      * `max_pairs` — 10. A cap on concentration, not an optimisation: without it a block that
        happens to pass 40 pairs takes 40 positions and one that passes 2 takes 2, and the book
        size swings with the test's mood rather than with the opportunity.
      * `alpha` — 0.05, the same threshold Phase 1 used.
      * `max_half_life` — 21 bars, applied only when a configuration turns the filter on. Tied
        to the block length rather than picked: at three half-lives to full decay, a 21-bar
        half-life is the slowest spread that can complete a reversion inside a 63-bar block.
    """

    test_window: int = 63
    warmup: int = 126
    max_pairs: int = 10
    alpha: float = 0.05
    min_half_life: float = 1.0
    max_half_life: float = 21.0

    def __post_init__(self) -> None:
        if self.test_window < 1:
            raise ValueError(f"test_window must be >= 1, got {self.test_window}")
        if self.max_pairs < 1:
            raise ValueError(f"max_pairs must be >= 1, got {self.max_pairs}")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")


@dataclass(frozen=True)
class PairScan:
    """One candidate pair's Engle-Granger verdict over one formation window.

    A deliberately narrow record rather than the full `CointegrationResult`: the scan runs with
    `require_i1=False` (I(1)-ness is a per-SERIES property, computed once per window instead of
    once per pair — see `cointegration.analyze_pair`'s note on cost), which would leave that
    object's `y_is_i1`/`x_is_i1` fields reading True without having been tested. `both_i1` here
    carries the per-series result that was actually computed.
    """

    y: str  # dependent leg, as chosen by Engle-Granger's stronger direction
    x: str
    eg_pvalue: float
    hedge_ratio: float
    half_life: float
    both_i1: bool


class PairScanner:
    """Memoised cointegration scans over formation windows of a fixed price panel.

    The cache key is (end position, formation length) — never a configuration — because pair
    selection depends on the window and not on the z-thresholds. 36 configurations over 20
    blocks therefore cost 2 x 20 scans, not 720. Results are returned in a fixed candidate
    order, so selection is deterministic run to run.
    """

    def __init__(self, prices: pd.DataFrame, *, candidates: Sequence[tuple[str, str]] | None = None):
        self._log = log_prices(prices)
        self._candidates = (
            list(candidates) if candidates is not None else candidate_pairs(list(prices.columns))
        )
        self._cache: dict[tuple[int, int], tuple[PairScan, ...]] = {}

    @property
    def candidates(self) -> list[tuple[str, str]]:
        return list(self._candidates)

    @property
    def n_scans(self) -> int:
        """How many distinct formation windows were actually tested. Exposed so a test can prove
        the cache is doing its job rather than assuming it."""
        return len(self._cache)

    def scan(self, end_pos: int, formation: int) -> tuple[PairScan, ...]:
        """Engle-Granger every candidate over `log_prices.iloc[end_pos - formation : end_pos]`.

        `end_pos` is EXCLUSIVE — the window ends on the bar before the block opens, so the
        selection never sees a bar it will then trade.
        """
        key = (end_pos, formation)
        if key in self._cache:
            return self._cache[key]
        start = end_pos - formation
        if start < 0:
            raise ValueError(
                f"formation window of {formation} bars ending at position {end_pos} runs off the "
                "front of the panel — extend the burn-in or start the evaluation later"
            )
        window = self._log.iloc[start:end_pos]
        # I(1)-ness is per SERIES, so it is computed once per window and reused across every
        # pair that leg appears in, rather than 2x per candidate.
        i1 = {col: is_i1(window[col].to_numpy()) for col in window.columns}
        out: list[PairScan] = []
        for a, b in self._candidates:
            res = analyze_both_directions(
                window[a].to_numpy(),
                window[b].to_numpy(),
                a_name=a,
                b_name=b,
                require_i1=False,
                max_half_life=None,  # the bound is a per-configuration filter, applied later
            )
            out.append(
                PairScan(
                    y=res.y_name,
                    x=res.x_name,
                    eg_pvalue=res.eg_pvalue,
                    hedge_ratio=res.hedge_ratio,
                    half_life=res.half_life,
                    both_i1=bool(i1[a] and i1[b]),
                )
            )
        self._cache[key] = tuple(out)
        return self._cache[key]


def select_pairs(
    scans: Iterable[PairScan], config: GridConfig, spec: WalkForwardSpec
) -> list[tuple[str, str]]:
    """The pairs a configuration would trade in the block following this scan.

    A pair qualifies when it rejects a unit root in the spread at `alpha`, both legs are I(1)
    (the Engle-Granger precondition), and the spread has a finite half-life of at least one bar
    — plus, when the configuration's half-life filter is on, at most `spec.max_half_life`.

    Ranked by p-value ascending and cut at `max_pairs`. Ties break on the pair label so the
    selection is deterministic; without that, two pairs with identical p-values could swap
    places between runs and quietly change the reported number.
    """
    eligible = [
        s
        for s in scans
        if s.eg_pvalue < spec.alpha
        and s.both_i1
        and np.isfinite(s.half_life)
        and s.half_life >= spec.min_half_life
        and (not config.half_life_filter or s.half_life <= spec.max_half_life)
    ]
    eligible.sort(key=lambda s: (s.eg_pvalue, s.y, s.x))
    return [(s.y, s.x) for s in eligible[: spec.max_pairs]]


@dataclass(frozen=True)
class StepRecord:
    """What one block did, so any block can be opened up and argued with."""

    step: int
    formation_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    n_candidates: int
    n_selected: int
    pairs: tuple[str, ...]


@dataclass(eq=False)
class WalkForwardResult:
    """The concatenated out-of-sample record for ONE configuration over a span of blocks."""

    config: GridConfig
    gross_returns: pd.Series
    net_returns: pd.Series
    costs: pd.Series
    turnover: pd.Series
    trades: pd.DataFrame
    steps: list[StepRecord] = field(default_factory=list)

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def blocks_with_no_pairs(self) -> int:
        """Blocks where nothing passed the cointegration test — flat, by design, not by bug."""
        return sum(1 for s in self.steps if s.n_selected == 0)


def _empty_block(index: pd.Index) -> dict[str, pd.Series]:
    zeros = pd.Series(0.0, index=index)
    return {"gross": zeros, "net": zeros.copy(), "cost": zeros.copy(), "turnover": zeros.copy()}


def walk_forward(
    prices: pd.DataFrame,
    config: GridConfig,
    *,
    start_pos: int,
    n_steps: int,
    spec: WalkForwardSpec | None = None,
    scanner: PairScanner | None = None,
    kelly: KellyParams | None = None,
    costs: CostModel | None = None,
) -> WalkForwardResult:
    """Run one configuration over `n_steps` consecutive out-of-sample blocks.

    `start_pos` is the integer position in `prices` of the first traded bar. The panel must hold
    `spec.warmup + config.formation` bars before it — the formation window that selects the
    pairs and fits the hedge ratio, plus the warm-up the volatility and Kelly estimators need so
    the block does not open unsized.

    Returned series cover ONLY the traded blocks: the warm-up and formation bars are the price
    of an honest first bar, not part of the result.
    """
    spec = spec or WalkForwardSpec()
    kelly = kelly or KellyParams()
    costs = costs or CostModel()
    scanner = scanner or PairScanner(prices)
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")

    burn_in = spec.warmup + config.formation
    if start_pos < burn_in:
        raise ValueError(
            f"start_pos={start_pos} leaves only {start_pos} bars of history, but this "
            f"configuration needs {burn_in} (formation {config.formation} + warm-up {spec.warmup})"
        )
    last_bar = start_pos + n_steps * spec.test_window
    if last_bar > len(prices):
        raise ValueError(
            f"{n_steps} blocks of {spec.test_window} bars from position {start_pos} needs "
            f"{last_bar} rows; the panel has {len(prices)}"
        )

    params = config.signal_params()
    chunks: list[dict[str, pd.Series]] = []
    ledgers: list[pd.DataFrame] = []
    records: list[StepRecord] = []

    for step in range(n_steps):
        t0 = start_pos + step * spec.test_window
        t1 = t0 + spec.test_window  # exclusive
        scans = scanner.scan(t0, config.formation)
        pairs = select_pairs(scans, config, spec)
        test_index = prices.index[t0:t1]
        records.append(
            StepRecord(
                step=step,
                formation_start=prices.index[t0 - config.formation],
                test_start=test_index[0],
                test_end=test_index[-1],
                n_candidates=len(scans),
                n_selected=len(pairs),
                pairs=tuple(f"{y}~{x}" for y, x in pairs),
            )
        )
        if not pairs:
            chunks.append(_empty_block(test_index))
            continue

        # The slice a block is run on: warm-up | formation | block. Everything before `t0` exists
        # to warm the estimators; `trade_from` guarantees none of it is traded.
        book: PortfolioBacktest = backtest_portfolio(
            prices.iloc[t0 - burn_in : t1],
            pairs,
            window=config.formation,
            params=params,
            costs=costs,
            kelly=kelly,
            trade_from=test_index[0],
        )
        chunks.append(
            {
                "gross": book.gross_returns.loc[test_index],
                "net": book.net_returns.loc[test_index],
                "cost": book.costs.loc[test_index],
                "turnover": book.turnover.loc[test_index],
            }
        )
        if len(book.trades):
            ledger = book.trades.copy()
            ledger.insert(0, "step", step)
            ledgers.append(ledger)

    def _concat(key: str, name: str) -> pd.Series:
        return pd.concat([c[key] for c in chunks]).rename(name)

    trades = (
        pd.concat(ledgers, ignore_index=True).sort_values(["entry_date", "pair"], kind="stable")
        if ledgers
        else pd.DataFrame(columns=["step", "pair"])
    )
    return WalkForwardResult(
        config=config,
        gross_returns=_concat("gross", "gross"),
        net_returns=_concat("net", "net"),
        costs=_concat("cost", "cost"),
        turnover=_concat("turnover", "turnover"),
        trades=trades.reset_index(drop=True),
        steps=records,
    )
