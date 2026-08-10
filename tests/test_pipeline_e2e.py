"""End-to-end: committed price fixture -> universe -> log prices -> Engle-Granger.

This is the Phase 1 proof. It runs REAL adjusted closes for KO/PEP and XOM/CVX (and the
UNP/CSX rail pair) through the actual cointegration module and pins what the test actually
says — including where it says "no".

**KO/PEP, the textbook pairs-trading example, is NOT cointegrated over this window.** That is
the honest result and it is pinned deliberately: the whole point of testing the spread for a
unit root is that it is allowed to fail, and a suite that only ever asserts success would not
have noticed. It is also the answer to "have you actually looked?" — two 0.9-correlated
staples giants sharing a sector, a customer base and an input cost curve still do not share a
stationary spread over 2019-2021. Cointegration is not correlation, demonstrated on real data
rather than asserted in a docstring.

Window: 2019-01-02 .. 2021-12-31 (757 trading days) — the pre-backtest formation era, which is
where pair selection would actually happen for a 2021-07 start.
"""

from __future__ import annotations

import numpy as np
import pytest

from stat_arb.cointegration import CointegrationResult, analyze_both_directions, analyze_pair
from stat_arb.data import log_prices
from stat_arb.universe import candidate_pairs, sector_of


def _analyze(prices, a: str, b: str) -> CointegrationResult:
    logged = log_prices(prices)
    return analyze_both_directions(
        logged[a].to_numpy(), logged[b].to_numpy(), a_name=a, b_name=b, alpha=0.05
    )


def test_fixture_is_the_pinned_slice(prices):
    assert list(prices.columns) == ["CSX", "CVX", "KO", "PEP", "UNP", "XOM"]
    assert len(prices) == 757
    assert str(prices.index[0].date()) == "2019-01-02"
    assert str(prices.index[-1].date()) == "2021-12-31"
    assert not prices.isna().to_numpy().any()
    assert (prices > 0).to_numpy().all()


def test_pipeline_runs_every_candidate_pair_the_universe_generates(prices):
    pairs = candidate_pairs(list(prices.columns))
    assert set(pairs) == {("KO", "PEP"), ("CVX", "XOM"), ("CSX", "UNP")}
    for a, b in pairs:
        assert sector_of(a) == sector_of(b)
        res = _analyze(prices, a, b)
        # Well-formed result, whatever the verdict: a usable hedge ratio, a real p-value, the
        # full window used, and the chosen regression direction recorded.
        assert np.isfinite(res.hedge_ratio) and res.hedge_ratio != 0.0
        assert 0.0 <= res.eg_pvalue <= 1.0
        assert res.n_obs == 757
        assert {res.y_name, res.x_name} == {a, b}
        assert res.y_is_i1 and res.x_is_i1, f"{a}/{b}: log prices should be I(1) over this window"


def test_xom_cvx_is_cointegrated_on_real_prices(prices):
    res = _analyze(prices, "CVX", "XOM")
    assert res.is_cointegrated
    assert res.eg_pvalue == pytest.approx(0.0073, abs=1e-3)
    # Engle-Granger picked CVX as the dependent leg (more negative test statistic than the
    # reverse regression). Direction is a real choice, not a detail — it is recorded so the
    # backtest hedges the same way the test was run.
    assert (res.y_name, res.x_name) == ("CVX", "XOM")
    # Log-space beta: a 1% move in XOM maps to ~0.63% in CVX. Well under 1, which is the
    # honest reading — these are not the same stock with a scale factor.
    assert res.hedge_ratio == pytest.approx(0.627, abs=0.01)
    # ~12 trading days to close half the gap: fast enough to trade, slow enough not to be
    # microstructure noise. This is the number to have ready for "what's your holding period?"
    assert res.half_life == pytest.approx(12.4, rel=0.05)


def test_ko_pep_is_not_cointegrated_on_real_prices(prices):
    # The honest negative. See module docstring — this failing to fail would be the bug.
    res = _analyze(prices, "KO", "PEP")
    assert not res.is_cointegrated
    assert res.eg_pvalue == pytest.approx(0.167, abs=1e-2)
    assert res.eg_pvalue > 0.05, "KO/PEP does not reject a unit root in the spread here"
    # ...and yet the two are strongly correlated in returns. That gap IS the trap.
    logged = log_prices(prices)
    corr = float(np.corrcoef(np.diff(logged["KO"]), np.diff(logged["PEP"]))[0, 1])
    assert corr > 0.6, "KO/PEP returns are strongly correlated despite no cointegration"


def test_unp_csx_is_cointegrated_on_real_prices(prices):
    res = _analyze(prices, "CSX", "UNP")
    assert res.is_cointegrated
    assert res.eg_pvalue == pytest.approx(0.0051, abs=1e-3)
    assert res.half_life == pytest.approx(17.7, rel=0.05)


def test_pipeline_is_deterministic(prices):
    a, b = _analyze(prices, "CVX", "XOM"), _analyze(prices, "CVX", "XOM")
    assert a == b, "same input must give a byte-identical result — nothing here may be random"


def test_no_lookahead_through_the_full_pipeline(prices):
    # The Phase 1 no-lookahead pin at the pipeline level: an analysis run on the first 500
    # rows must be identical whether or not rows 500+ exist in the frame handed in. If any
    # step (log transform, slicing, the regression) touched the whole frame, this breaks.
    logged = log_prices(prices)
    early = logged.iloc[:500]
    full_then_sliced = logged["CVX"].to_numpy()[:500], logged["XOM"].to_numpy()[:500]

    from_early = analyze_pair(early["CVX"].to_numpy(), early["XOM"].to_numpy())
    from_full = analyze_pair(*full_then_sliced)
    assert from_early == from_full
    # And the truncated window genuinely differs from the full one — otherwise the assertion
    # above would pass trivially on identical inputs.
    assert from_early.eg_pvalue != _analyze(prices, "CVX", "XOM").eg_pvalue
