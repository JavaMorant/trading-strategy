"""The traded universe: a FIXED, documented list of liquid US large-caps, sector-tagged,
plus within-sector candidate pair generation.

## The survivorship caveat — read this before quoting any number from this repo

This universe is **not** point-in-time S&P 500 membership. It is a hand-fixed list of names
chosen (in 2026) because they were liquid large-caps *continuously listed across the whole
sample*, 2019-01-01 to 2026-07-31. That is a deliberate, labelled simplification, not an
oversight — reconstructing point-in-time membership was explicitly descoped.

What it costs, stated in the direction it biases:

  * **Survivorship bias.** Every name here survived to 2026. Companies that were delisted,
    acquired, or fell out of the index during the sample are absent — and those are exactly
    the names whose spreads blow out and never revert. A pairs strategy is SHORT the tail
    risk of a leg being taken over or going bust, so excluding the casualties makes the
    backtest look **better than reality**. The bias is optimistic. Assume the true Sharpe is
    lower than whatever this repo reports.
  * **Look-ahead in universe selection.** Knowing in 2026 which names were liquid mega-caps
    for the previous seven years is information a trader in 2021 did not have. This is a
    selection-stage look-ahead; it is separate from (and not fixed by) the no-look-ahead
    discipline enforced inside the signal/hedge-ratio code.
  * **The free fix, if pressed:** the MIT-licensed `fja05680/sp500` point-in-time membership
    list. Not used here. Say "documented, not fixed" — do not claim it is handled.

One ticker-history note worth knowing before it is asked: META traded as FB until June 2022.
The data source serves the history continuously under META, so the series is intact; it is a
renamed ticker, not a survivorship artefact.

## Why within-sector pairs only

Candidate pairs are generated **within GICS-style sector only**. Cointegration tests run over
enough unrelated pairs will find "cointegrated" pairs by chance — that is what a 5% test does.
An economic prior (same sector => shared demand, input costs, regulatory and rate exposure)
is what makes a statistical rejection mean something rather than being one of N multiple
comparisons. It also shrinks the search: 57 names is C(57,2) = 1596 unordered pairs
unrestricted, versus **123** within-sector. Fewer tests, fewer false positives to correct for,
and a story for every pair that survives.

(That 123 is pinned by `test_universe.py` rather than trusted to a docstring: this line said
108 until it was checked against the code, which is the failure mode the whole repo is about.
The count is sum over sectors of C(n_s, 2) = 5*C(6,2) + 3*C(5,2) + 3*C(4,2) = 75 + 30 + 18.)

Sector labels are the standard GICS sectors, assigned by hand and pinned here. They are used
only to partition the candidate set — nothing downstream depends on them being current.
"""

from __future__ import annotations

from itertools import combinations

# Fixed universe: 57 tickers, 11 GICS sectors, every name continuously listed over the full
# 2019-01-01 -> 2026-07-31 sample. Order within each sector is stable so pair generation is
# deterministic run to run (a shuffled candidate list silently changes which pair wins a tie).
SECTORS: dict[str, tuple[str, ...]] = {
    "Information Technology": ("AAPL", "MSFT", "NVDA", "AVGO", "TXN", "QCOM"),
    "Health Care": ("JNJ", "PFE", "MRK", "ABBV", "AMGN"),
    "Financials": ("JPM", "BAC", "WFC", "C", "GS", "MS"),
    "Consumer Staples": ("KO", "PEP", "PG", "CL", "KMB", "MDLZ"),
    "Consumer Discretionary": ("HD", "LOW", "MCD", "SBUX", "TJX"),
    "Energy": ("XOM", "CVX", "COP", "EOG", "PSX", "VLO"),
    "Industrials": ("UNP", "CSX", "NSC", "HON", "EMR", "ETN"),
    "Communication Services": ("GOOGL", "META", "T", "VZ"),
    "Utilities": ("NEE", "DUK", "SO", "D", "AEP"),
    "Real Estate": ("AMT", "CCI", "PLD", "PSA"),
    "Materials": ("LIN", "APD", "SHW", "ECL"),
}

# Flattened, sorted — the canonical download/column order.
UNIVERSE: tuple[str, ...] = tuple(sorted(t for group in SECTORS.values() for t in group))

SECTOR_OF: dict[str, str] = {t: sector for sector, group in SECTORS.items() for t in group}

if len(UNIVERSE) != len(SECTOR_OF):
    raise AssertionError("a ticker appears in two sectors — sector partition must be disjoint")


def tickers() -> list[str]:
    """The full fixed universe, sorted. Survivorship-biased by construction — see module docstring."""
    return list(UNIVERSE)


def sector_of(ticker: str) -> str:
    """GICS-style sector for `ticker`. Raises loudly on an unknown ticker rather than
    returning a bucket like "Unknown" — a silent bucket would quietly create cross-sector
    pairs, which is the one thing this module exists to prevent.
    """
    try:
        return SECTOR_OF[ticker]
    except KeyError:
        raise KeyError(f"{ticker!r} is not in the fixed universe ({len(UNIVERSE)} tickers)") from None


def candidate_pairs(subset: list[str] | tuple[str, ...] | None = None) -> list[tuple[str, str]]:
    """All unordered within-sector pairs, as (a, b) with a < b alphabetically.

    `subset` restricts generation to tickers you actually have clean data for — pass the
    columns of the loaded price panel, never the full universe, or you will generate pairs
    for names the backtest cannot trade.

    The (a, b) ordering here is alphabetical and carries NO claim about which leg is the
    dependent variable. Engle-Granger is order-dependent; resolving that is the job of
    `cointegration.analyze_both_directions`, which records the direction it picked.
    """
    if subset is None:
        chosen = set(UNIVERSE)
    else:
        chosen = set(subset)
        unknown = sorted(chosen - set(UNIVERSE))
        if unknown:
            raise KeyError(f"not in the fixed universe: {unknown}")

    pairs: list[tuple[str, str]] = []
    for sector in SECTORS:
        members = sorted(t for t in SECTORS[sector] if t in chosen)
        pairs.extend(combinations(members, 2))
    return sorted(pairs)
