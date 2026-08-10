"""Pinned tests for the fixed universe and within-sector pair generation.

The properties worth pinning here are the ones whose failure is silent: a ticker in two
sectors, a cross-sector pair sneaking into the candidate set, or a non-deterministic pair
ordering (which would quietly change which pair wins a tie in the sweep, run to run).
"""

from itertools import combinations

import pytest

from stat_arb.universe import SECTORS, UNIVERSE, candidate_pairs, sector_of, tickers


def test_universe_is_the_documented_size_and_shape():
    assert 40 <= len(UNIVERSE) <= 60, "brief fixes the universe at ~40-60 names"
    assert len(set(UNIVERSE)) == len(UNIVERSE), "duplicate ticker in the universe"
    assert list(UNIVERSE) == sorted(UNIVERSE), "UNIVERSE must be sorted — it is the column order"
    assert tickers() == list(UNIVERSE)


def test_sectors_partition_the_universe():
    flat = [t for group in SECTORS.values() for t in group]
    assert sorted(flat) == list(UNIVERSE), "sector map and UNIVERSE disagree"
    assert len(set(flat)) == len(flat), "a ticker appears in two sectors"
    # Every sector must be able to produce at least one pair, or it is dead weight.
    for sector, group in SECTORS.items():
        assert len(group) >= 2, f"{sector} has {len(group)} member(s) — cannot form a pair"


def test_sector_lookup_and_loud_failure_on_unknown():
    assert sector_of("KO") == sector_of("PEP") == "Consumer Staples"
    assert sector_of("XOM") == sector_of("CVX") == "Energy"
    assert sector_of("UNP") == sector_of("CSX") == "Industrials"
    # Must raise, not return an "Unknown" bucket — a bucket would create cross-sector pairs.
    with pytest.raises(KeyError, match="not in the fixed universe"):
        sector_of("TSLA")


def test_candidate_pairs_are_within_sector_only():
    pairs = candidate_pairs()
    assert pairs, "no candidate pairs generated"
    for a, b in pairs:
        assert a < b, f"pair ({a}, {b}) is not alphabetically ordered"
        assert sector_of(a) == sector_of(b), f"cross-sector pair leaked in: {a}/{b}"
    assert len(set(pairs)) == len(pairs), "duplicate candidate pair"
    expected = sum(len(list(combinations(g, 2))) for g in SECTORS.values())
    assert len(pairs) == expected
    # Pinned as a literal as well as a formula. The module docstring claimed 108 for weeks —
    # a number nobody had run — and the search size is quoted in the README and in the
    # multiple-comparisons argument, so it has to be the real one.
    assert len(pairs) == 123, "the documented candidate count moved; update universe.py + README"


def test_named_pairs_present_and_cross_sector_absent():
    pairs = set(candidate_pairs())
    assert ("KO", "PEP") in pairs
    assert ("CVX", "XOM") in pairs
    assert ("CSX", "UNP") in pairs
    # KO is Staples, XOM is Energy: no economic prior, so it must never be a candidate.
    assert ("KO", "XOM") not in pairs
    assert ("AAPL", "JPM") not in pairs


def test_candidate_pairs_are_deterministic():
    assert candidate_pairs() == candidate_pairs()
    # Set input, so the caller's iteration order cannot leak into the output ordering.
    assert candidate_pairs(["KO", "PEP", "XOM", "CVX"]) == candidate_pairs(["CVX", "XOM", "PEP", "KO"])


def test_subset_restricts_generation():
    subset = ["KO", "PEP", "XOM", "CVX", "UNP", "CSX"]
    pairs = candidate_pairs(subset)
    assert set(pairs) == {("KO", "PEP"), ("CVX", "XOM"), ("CSX", "UNP")}
    for a, b in pairs:
        assert a in subset and b in subset, "generated a pair for a ticker we have no data for"


def test_subset_with_unknown_ticker_raises():
    with pytest.raises(KeyError, match="not in the fixed universe"):
        candidate_pairs(["KO", "PEP", "NOTATICKER"])
