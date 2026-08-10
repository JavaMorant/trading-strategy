# Test fixture provenance

`prices_fixture.csv` — split- and dividend-adjusted daily closes, written full-precision
(`%.17g`, read back with `float_precision="round_trip"`) so the pinned statistics in
`test_pipeline_e2e.py` are bit-reproducible.

| | |
|---|---|
| Tickers | CSX, CVX, KO, PEP, UNP, XOM |
| Range | 2019-01-02 .. 2021-12-31 (757 trading days) |
| Source | slice of the pinned universe snapshot (`data/manifest.json`), via `yfinance`, `auto_adjust=True` |
| Snapshot SHA256 | `d9b3656def5bede779c802dedeecc413055f60bc112077d4d91d103c366e9a28` |
| Regenerate | `uv run python -m stat_arb.data` then re-slice (see `PROGRESS.md`) |

Two same-sector pairs the brief names (KO/PEP Consumer Staples, XOM/CVX Energy) plus the
UNP/CSX rail pair, so the suite exercises both a cointegration rejection and a non-rejection
on real prices.

Committed as CSV, not parquet: `*.parquet` is gitignored (snapshots are refetched, not
committed) and a CSV diffs and survives library upgrades. It is small enough to live in git.
