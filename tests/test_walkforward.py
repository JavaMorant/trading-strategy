"""Walk-forward invariants — the ones that decide whether "out-of-sample" is a fact or a word.

These run on the committed 6-ticker price fixture (757 bars, 2019-2021), not on the full
snapshot: the point here is the PROTOCOL, and a protocol bug shows up on six tickers exactly as
well as on fifty-seven while running in seconds. The real numbers come from `stat_arb.run` over
the full panel and live in `results/metrics.md`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stat_arb.costs import ZERO_COSTS, CostModel
from stat_arb.walkforward import (
    FORMATION_GRID,
    HALF_LIFE_FILTER_GRID,
    Z_ENTRY_GRID,
    Z_EXIT_GRID,
    GridConfig,
    PairScan,
    PairScanner,
    WalkForwardSpec,
    default_grid,
    select_pairs,
    walk_forward,
)

# The fixture is 757 bars. A 126-bar formation plus 126 warm-up leaves room for a handful of
# short blocks, which is all a protocol test needs.
SPEC = WalkForwardSpec(test_window=42, warmup=126, max_pairs=3)
CONFIG = GridConfig(z_entry=2.0, z_exit=0.5, formation=126, half_life_filter=False)
START = SPEC.warmup + CONFIG.formation  # 252
N_STEPS = 5


# ---------------------------------------------------------------------------------------
# The grid
# ---------------------------------------------------------------------------------------


def test_grid_is_exactly_thirty_six_distinct_valid_configurations():
    """N for the deflated Sharpe is this number, so it is pinned rather than described. Every
    combination must also be constructible — `SignalParams` rejects z_exit >= z_entry, and a
    silently-dropped combination would make the reported N a lie."""
    grid = default_grid()
    assert len(grid) == 36
    assert len(grid) == len(Z_ENTRY_GRID) * len(Z_EXIT_GRID) * len(FORMATION_GRID) * len(
        HALF_LIFE_FILTER_GRID
    )
    assert len({c.label for c in grid}) == 36, "labels must be unique or the report collides"
    for config in grid:
        config.signal_params()  # raises if the thresholds are invalid


def test_no_grid_configuration_has_a_degenerate_exit_threshold():
    """The bug this grid caught, pinned so it cannot come back.

    The exit rule is the band `|z| <= z_exit`. At z_exit = 0.0 that requires the z-score to be
    EXACTLY zero, which does not happen on float price data — so the arm silently means "never
    take profit", and it also freezes the re-arm branch, leaving a stopped-out pair dead. The
    first committed grid contained that arm and it WON the dev selection with zero of its 155
    trades exiting at the mean. Any z_exit that cannot fire is not a parameter value.
    """
    assert 0.0 not in Z_EXIT_GRID
    assert all(c.z_exit > 0 for c in default_grid())


def test_every_configuration_actually_takes_profit_at_the_mean(prices):
    """The behavioural half of the test above: it is not enough that z_exit > 0 in the tuple —
    each configuration must produce real `exit` events on real prices. This is what would have
    caught the degenerate arm without anyone noticing the inequality."""
    for z_exit in Z_EXIT_GRID:
        config = GridConfig(z_entry=1.5, z_exit=z_exit, formation=126, half_life_filter=False)
        res = walk_forward(prices, config, start_pos=START, n_steps=N_STEPS, spec=SPEC)
        events = res.trades["exit_event"].value_counts().to_dict() if len(res.trades) else {}
        assert events.get("exit", 0) > 0, f"z_exit={z_exit} never exits at the mean: {events}"


# ---------------------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------------------


def _scan(y, x, p, hl, i1=True) -> PairScan:
    return PairScan(y=y, x=x, eg_pvalue=p, hedge_ratio=1.0, half_life=hl, both_i1=i1)


def test_selection_ranks_by_pvalue_and_respects_the_cap():
    scans = [
        _scan("A", "B", 0.04, 10.0),
        _scan("C", "D", 0.001, 10.0),
        _scan("E", "F", 0.02, 10.0),
        _scan("G", "H", 0.30, 10.0),  # fails alpha
    ]
    spec = WalkForwardSpec(max_pairs=2)
    assert select_pairs(scans, CONFIG, spec) == [("C", "D"), ("E", "F")]


def test_selection_enforces_the_engle_granger_i1_precondition():
    scans = [_scan("A", "B", 0.001, 10.0, i1=False), _scan("C", "D", 0.01, 10.0, i1=True)]
    assert select_pairs(scans, CONFIG, WalkForwardSpec()) == [("C", "D")]


def test_half_life_filter_is_the_only_difference_between_the_two_arms():
    scans = [_scan("A", "B", 0.001, 60.0), _scan("C", "D", 0.01, 8.0)]
    spec = WalkForwardSpec(max_half_life=21.0)
    off = GridConfig(z_entry=2.0, z_exit=0.5, formation=126, half_life_filter=False)
    on = GridConfig(z_entry=2.0, z_exit=0.5, formation=126, half_life_filter=True)
    assert select_pairs(scans, off, spec) == [("A", "B"), ("C", "D")]
    assert select_pairs(scans, on, spec) == [("C", "D")], "60-bar half-life is slower than the cap"


def test_selection_rejects_a_spread_with_no_finite_half_life():
    """A nan half-life means the AR(1) fit found no mean reversion at all. A p-value alone is not
    permission to trade something that does not revert."""
    scans = [_scan("A", "B", 0.001, float("nan")), _scan("C", "D", 0.001, 0.4)]
    assert select_pairs(scans, CONFIG, WalkForwardSpec(min_half_life=1.0)) == []


def test_selection_is_deterministic_under_tied_pvalues():
    tied = [_scan("Z", "Y", 0.01, 5.0), _scan("A", "B", 0.01, 5.0)]
    assert select_pairs(tied, CONFIG, WalkForwardSpec()) == [("A", "B"), ("Z", "Y")]
    assert select_pairs(list(reversed(tied)), CONFIG, WalkForwardSpec()) == [("A", "B"), ("Z", "Y")]


# ---------------------------------------------------------------------------------------
# The scanner
# ---------------------------------------------------------------------------------------


def test_scanner_window_ends_before_the_block_it_selects_for(prices):
    """The whole selection story in one assertion: mutating the bar the block OPENS on, and every
    bar after it, must not change what the scan says. If it does, pairs are being chosen with
    knowledge of the window they are about to be traded in."""
    scanner = PairScanner(prices)
    before = scanner.scan(300, 126)

    tampered = prices.copy()
    tampered.iloc[300:] *= 1.35
    after = PairScanner(tampered).scan(300, 126)
    assert before == after

    # ...and the window genuinely matters, so the assertion above is not passing on inertia.
    tampered_past = prices.copy()
    tampered_past.iloc[280:300] *= 1.35
    assert PairScanner(tampered_past).scan(300, 126) != before


def test_scanner_caches_per_window_not_per_configuration(prices):
    """36 configurations must not pay for 36 scans of the same window — and, more importantly,
    must all receive the SAME scan, or two configurations could disagree about which pairs were
    cointegrated over identical data."""
    scanner = PairScanner(prices)
    first = scanner.scan(300, 126)
    assert scanner.n_scans == 1
    assert scanner.scan(300, 126) is first
    assert scanner.n_scans == 1
    scanner.scan(300, 252)  # a different formation length is a different window
    assert scanner.n_scans == 2


def test_scanner_refuses_a_window_that_runs_off_the_front_of_the_panel(prices):
    with pytest.raises(ValueError, match="runs off the front"):
        PairScanner(prices).scan(100, 252)


# ---------------------------------------------------------------------------------------
# The walk-forward itself
# ---------------------------------------------------------------------------------------


def test_walk_forward_returns_only_the_traded_blocks(prices):
    res = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC)
    assert len(res.net_returns) == N_STEPS * SPEC.test_window
    assert res.net_returns.index[0] == prices.index[START]
    assert res.net_returns.index[-1] == prices.index[START + N_STEPS * SPEC.test_window - 1]
    assert res.n_steps == N_STEPS
    # The warm-up and formation bars are the price of an honest first bar, not part of the result.
    assert res.net_returns.index[0] > prices.index[SPEC.warmup]


def test_future_prices_cannot_change_any_earlier_block(prices):
    """The invariant that makes the dev/holdout split meaningful.

    Truncating the panel immediately after block k must leave blocks 0..k byte-identical. If the
    walk-forward leaked anything across a block boundary — a scan window, a rolling estimator, a
    carried position — this is where it would show, because the later data simply would not exist.
    """
    full = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC)
    cut_at = START + 3 * SPEC.test_window
    truncated = walk_forward(prices.iloc[:cut_at], CONFIG, start_pos=START, n_steps=3, spec=SPEC)

    pd.testing.assert_series_equal(truncated.net_returns, full.net_returns.iloc[: 3 * SPEC.test_window])
    pd.testing.assert_series_equal(truncated.gross_returns, full.gross_returns.iloc[: 3 * SPEC.test_window])
    pd.testing.assert_series_equal(truncated.turnover, full.turnover.iloc[: 3 * SPEC.test_window])
    assert [s.pairs for s in truncated.steps] == [s.pairs for s in full.steps[:3]]


def test_every_block_opens_flat(prices):
    """A position carried in from the formation window is a position taken on a pair that had not
    been selected yet — selection lookahead, even though every estimator is trailing-only.

    **This test is a weak one and the docstring says so rather than letting it look strong.** It
    passed for the whole life of the shipped run while 4 of the 20 real blocks opened holding an
    inherited position: `trade_from` masked the HELD exposure, so the bar at `trade_from` kept
    `decided[t0 - 1]`. The 6-ticker fixture simply never lands a decision on a block boundary,
    so there was nothing here to catch. The sharp version constructs the case at the engine
    level — `test_backtest.py::test_trade_from_cannot_inherit_a_position_decided_before_the_
    block_opened`. This one now checks TURNOVER as well as P&L, since an inherited mark shows up
    as entry turnover on the opening bar even when that bar's return happens to be zero.
    """
    res = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC)
    for step in res.steps:
        first_bar_return = float(res.gross_returns.loc[step.test_start])
        first_bar_turnover = float(res.turnover.loc[step.test_start])
        assert first_bar_return == 0.0, (
            f"block {step.step} earned {first_bar_return} on its opening bar, so it was already "
            "holding something when it opened"
        )
        assert first_bar_turnover == 0.0, (
            f"block {step.step} traded {first_bar_turnover} on its opening bar; the first live "
            "position is decided on that bar and held (and paid for) on the next one"
        )


def test_pairs_are_reselected_and_actually_change_between_blocks(prices):
    """If the same pairs were chosen every block the walk-forward would be decorative."""
    res = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC)
    selections = [s.pairs for s in res.steps]
    assert len({selections[0]} | set(selections)) > 1, "selection never changed across blocks"
    assert all(s.n_selected <= SPEC.max_pairs for s in res.steps)
    assert all(s.n_candidates == len(PairScanner(prices).candidates) for s in res.steps)


def test_a_block_with_no_cointegrated_pair_earns_exactly_zero(prices):
    """No signal, no book. The correct answer is a flat stretch, not a forced position."""
    impossible = WalkForwardSpec(test_window=42, warmup=126, max_pairs=3, alpha=1e-12)
    res = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=impossible)
    assert res.blocks_with_no_pairs == N_STEPS
    assert (res.net_returns == 0.0).all()
    assert (res.turnover == 0.0).all()
    assert len(res.trades) == 0


def test_costs_reduce_the_book_and_feed_back_into_position_size(prices):
    """Two invariants, and the second one is easy to assert backwards.

    1. Within any single run, `net = gross - costs` exactly, and costs are never negative.
    2. Raising the cost assumption lowers the net book — **and the gross book too.** Gross
       falling looks like a bug until you remember that `kelly_sized_pair` sizes off NET
       returns: a more expensive strategy has a smaller measured edge, so it is allocated less
       capital, so it earns less gross. That feedback is the whole reason to size on net rather
       than gross, and a test asserting the two gross books were identical would be pinning the
       error rather than the behaviour.
    """
    books = {
        label: walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC, costs=model)
        for label, model in [
            ("zero", ZERO_COSTS),
            ("base", CostModel()),
            ("quadruple", CostModel(commission_bps=2.0, half_spread_bps=8.0)),
        ]
    }
    for book in books.values():
        assert (book.costs >= 0).all()
        assert (book.net_returns <= book.gross_returns + 1e-15).all()
        pd.testing.assert_series_equal(
            book.net_returns, book.gross_returns - book.costs, check_names=False
        )

    order = ["zero", "base", "quadruple"]
    costs = [books[k].costs.sum() for k in order]
    nets = [books[k].net_returns.sum() for k in order]
    grosses = [books[k].gross_returns.sum() for k in order]
    assert costs[0] == 0.0 and costs[1] > 0
    assert all(b > a for a, b in zip(costs, costs[1:])), f"cost did not rise with the model: {costs}"
    assert all(b < a for a, b in zip(nets, nets[1:])), f"net did not fall with costs: {nets}"
    assert all(b < a for a, b in zip(grosses, grosses[1:])), (
        f"gross must fall too — Kelly sizes off net edge, so dearer costs mean smaller "
        f"positions: {grosses}"
    )


def test_walk_forward_is_deterministic(prices):
    a = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC)
    b = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC)
    pd.testing.assert_series_equal(a.net_returns, b.net_returns)
    assert [s.pairs for s in a.steps] == [s.pairs for s in b.steps]


def test_walk_forward_refuses_to_start_without_enough_history(prices):
    with pytest.raises(ValueError, match="bars of history"):
        walk_forward(prices, CONFIG, start_pos=200, n_steps=2, spec=SPEC)
    with pytest.raises(ValueError, match="the panel has"):
        walk_forward(prices, CONFIG, start_pos=START, n_steps=99, spec=SPEC)


def test_trade_ledger_reconciles_to_the_return_series(prices):
    """Same invariant Phase 2 pinned for a single book, now across concatenated blocks: if the
    ledger and the P&L series disagree, one of the two reported numbers is fiction."""
    res = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC)
    assert len(res.trades) > 0
    assert res.trades["net_return"].sum() == pytest.approx(res.net_returns.sum(), abs=1e-10)
    assert set(res.trades["step"]).issubset(set(range(N_STEPS)))


def test_higher_entry_thresholds_trade_less(prices):
    """A sanity check on the grid axis that should be monotone: demanding a wider spread before
    entering must not produce MORE trades."""
    counts = []
    for z_entry in (1.5, 2.0, 2.5):
        config = GridConfig(z_entry=z_entry, z_exit=0.25, formation=126, half_life_filter=False)
        res = walk_forward(prices, config, start_pos=START, n_steps=N_STEPS, spec=SPEC)
        counts.append(len(res.trades))
    assert counts[0] >= counts[-1], f"entry threshold did not reduce activity: {counts}"


def test_step_records_describe_windows_that_do_not_overlap_and_tile_the_sample(prices):
    res = walk_forward(prices, CONFIG, start_pos=START, n_steps=N_STEPS, spec=SPEC)
    for previous, current in zip(res.steps, res.steps[1:]):
        assert previous.test_end < current.test_start, "blocks must not overlap"
        assert current.formation_start > previous.formation_start, "the window must roll forward"
    covered = sum(
        int(np.sum((res.net_returns.index >= s.test_start) & (res.net_returns.index <= s.test_end)))
        for s in res.steps
    )
    assert covered == len(res.net_returns), "the blocks must tile the reported series exactly"
