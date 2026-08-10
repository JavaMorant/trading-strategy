"""Price data: download once, pin it, fail loudly.

Loads split- and dividend-adjusted daily closes for the fixed universe (`universe.py`) over
2019-01-01 to 2026-07-31, caches them to `data/prices.parquet`, and writes `data/manifest.json`
recording the tickers, date range, row count and SHA256 of that file. The manifest is committed;
the parquet is gitignored and refetched. Run it with:

    uv run python -m stat_arb.data

## Why the sample starts in 2019 when the backtest starts in 2021

The evaluated window is roughly 2021-07 -> 2026-07. The extra two-and-a-half years exist so
the FIRST tradeable day already has a full formation window behind it. If the sample and the
backtest start on the same date, either the first months have no hedge ratio or the hedge
ratio is fitted on data the strategy is about to trade — which is look-ahead wearing a hat.
Burn-in data is cheap; a contaminated first year is not.

## Interview traps this module is built to survive

  * **"Adjusted" close, not close.** Splits and dividends both break a raw close series. A
    2-for-1 split halves the price overnight and a naive spread reads it as a -50% shock; a
    dividend does the same at smaller scale, systematically, on the ex-date. We take the
    adjusted series (`auto_adjust=True`) so the cointegrating relationship is in economic
    terms rather than corporate-action noise.
  * **The data source rewrites the past.** Every dividend a company pays retroactively
    changes every historical adjusted close before it. Re-downloading this panel in six
    months will NOT reproduce today's numbers — not because of a bug, but because the
    adjustment factors moved. That is precisely why the snapshot is cached and hashed: the
    SHA256 in `manifest.json` pins the exact bytes the reported results came from, and a
    mismatch on load raises rather than quietly serving different data. (Honest limit of the
    file hash: it detects a changed/corrupted local file. It is not a portable content hash —
    a different pyarrow version writing the same numbers can produce different bytes, so a
    hash mismatch means "re-verify", not automatically "the data changed".)
  * **`end` is inclusive here, exclusive in yfinance.** Ours is inclusive because "2019-01-01
    to 2026-07-31" means what it says; we add a day before calling the API. Getting this
    backwards silently drops the last bar of the sample and nothing ever complains.
  * **Missing data must be loud.** A ticker that half-downloaded, a series that starts late,
    a column of NaNs — all of these produce a backtest that runs cleanly and reports a
    fictional number. Every one of them raises `DataError` here instead.
  * **Forward-filling is not free.** A stale (carried-forward) price makes the spread look
    unchanged on a day it was not observed, which flatters mean-reversion. We allow it only
    for isolated one-off gaps (`max_ffill_days`, default 3) and never to manufacture a run of
    prices — anything longer fails validation instead.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from stat_arb.universe import UNIVERSE

DEFAULT_START = "2019-01-01"
DEFAULT_END = "2026-07-31"  # INCLUSIVE (see module docstring)

# repo_root/src/stat_arb/data.py -> repo_root/data
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CACHE_FILE = "prices.parquet"
MANIFEST_FILE = "manifest.json"

Downloader = Callable[[list[str], str, str], pd.DataFrame]


class DataError(RuntimeError):
    """Raised on anything that would let a silently-wrong price panel reach the backtest."""


def _yfinance_download(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Adjusted daily closes as a wide frame (index=Date, columns=tickers).

    `end` is INCLUSIVE here; yfinance's is exclusive, hence the +1 day.
    """
    import yfinance as yf  # imported lazily: unit tests must never need the network

    end_exclusive = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    raw = yf.download(
        tickers,
        start=start,
        end=end_exclusive,
        auto_adjust=True,  # "Close" comes back split- AND dividend-adjusted
        progress=False,
        threads=False,  # deterministic ordering; this is a once-per-project download
    )
    if raw is None or len(raw) == 0:
        raise DataError(f"yfinance returned no rows for {len(tickers)} tickers over {start}..{end}")

    # One ticker -> flat columns; many -> MultiIndex (field, ticker).
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
    return close


def _max_consecutive(mask: np.ndarray) -> int:
    """Longest run of True in a boolean array."""
    best = run = 0
    for flag in mask:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def _validate_panel(
    df: pd.DataFrame,
    tickers: list[str],
    *,
    min_coverage: float,
    max_ffill_days: int,
    edge_tolerance_rows: int,
) -> pd.DataFrame:
    """Reject anything unfit to trade, then return the cleaned panel. Raises `DataError`."""
    missing = sorted(set(tickers) - set(df.columns))
    if missing:
        raise DataError(f"no data returned for {len(missing)} ticker(s): {missing}")

    df = df.loc[:, tickers].copy()
    df = df.dropna(how="all")  # non-trading rows that leak in from the source calendar
    n = len(df)
    if n < 250:
        raise DataError(f"panel has only {n} rows — too short to form anything (need >=250)")

    problems: list[str] = []
    for t in tickers:
        col = df[t]
        coverage = float(col.notna().mean())
        if coverage < min_coverage:
            problems.append(f"{t}: only {coverage:.1%} of rows present (need >={min_coverage:.0%})")
            continue
        valid = np.flatnonzero(col.notna().to_numpy())
        if valid.size == 0:
            problems.append(f"{t}: entirely empty")
            continue
        # Listed late / delisted early relative to the rest of the panel. Either one silently
        # shortens the sample for every pair that ticker appears in.
        if valid[0] > edge_tolerance_rows:
            problems.append(f"{t}: series starts {valid[0]} rows late ({df.index[valid[0]].date()})")
        if valid[-1] < n - 1 - edge_tolerance_rows:
            problems.append(f"{t}: series ends {n - 1 - valid[-1]} rows early ({df.index[valid[-1]].date()})")
        # Interior holes. A gap longer than we are willing to forward-fill is a real data
        # problem; filling it would fabricate a flat stretch of spread (perfect fake
        # mean-reversion) and dropping the rows would silently shorten the sample for every
        # other pair in the panel. Neither is acceptable quietly, so it fails here.
        interior = col.isna().to_numpy()[valid[0] : valid[-1] + 1]
        longest = _max_consecutive(interior)
        if longest > max_ffill_days:
            problems.append(f"{t}: {longest}-day interior gap (max fillable is {max_ffill_days})")
    if problems:
        raise DataError("price panel failed validation:\n  - " + "\n  - ".join(problems))

    # Isolated gaps only. A longer hole is a real data problem and must not be papered over.
    df = df.ffill(limit=max_ffill_days)
    df = df.dropna(how="any")
    if len(df) < 250:
        raise DataError(f"only {len(df)} complete rows survived gap-filling (need >=250)")
    if df.isna().to_numpy().any():
        raise DataError("NaNs survived cleaning — refusing to hand a holed panel to the backtest")
    if (df <= 0).to_numpy().any():
        raise DataError("non-positive prices present — log prices would be undefined")
    return df


def sha256_file(path: Path) -> str:
    """SHA256 of a file's bytes, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_snapshot(df: pd.DataFrame, cache_dir: Path, start: str, end: str) -> dict:
    """Write the parquet + manifest. The manifest is the pin; commit it, not the parquet."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / CACHE_FILE
    df.to_parquet(cache_path, engine="pyarrow")

    manifest = {
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "yfinance (auto_adjust=True: split- and dividend-adjusted close)",
        "requested_start": start,
        "requested_end_inclusive": end,
        "first_date": str(df.index[0].date()),
        "last_date": str(df.index[-1].date()),
        "n_rows": int(len(df)),
        "n_tickers": int(df.shape[1]),
        "tickers": list(df.columns),
        "cache_file": CACHE_FILE,
        "sha256": sha256_file(cache_path),
        "caveat": (
            "Survivorship-biased fixed universe (see universe.py). Adjusted closes are "
            "retroactively revised by the source on every dividend, so a later re-download "
            "will not reproduce this file — that is what the SHA pins."
        ),
    }
    (cache_dir / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def read_manifest(cache_dir: Path | str = DATA_DIR) -> dict:
    """The committed pin. Raises `DataError` if there isn't one."""
    path = Path(cache_dir) / MANIFEST_FILE
    if not path.exists():
        raise DataError(f"no manifest at {path} — run `uv run python -m stat_arb.data` first")
    return json.loads(path.read_text())


def load_prices(
    tickers: list[str] | tuple[str, ...] | None = None,
    *,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    cache_dir: Path | str = DATA_DIR,
    refresh: bool = False,
    downloader: Downloader | None = None,
    min_coverage: float = 0.98,
    max_ffill_days: int = 3,
    edge_tolerance_rows: int = 5,
) -> pd.DataFrame:
    """Adjusted daily closes, cache-first. Wide frame: index=Date, columns=tickers.

    Serves from `cache_dir` when the cached snapshot covers the request AND its SHA256 still
    matches the manifest. Otherwise downloads, validates, and writes a new snapshot — but only
    when `refresh=True` or no cache exists, so a casual two-ticker call can never silently
    overwrite the pinned universe-wide snapshot the reported results came from.
    """
    requested = list(UNIVERSE) if tickers is None else sorted(set(tickers))
    if not requested:
        raise DataError("no tickers requested")
    cache_dir = Path(cache_dir)
    cache_path = cache_dir / CACHE_FILE

    if cache_path.exists() and not refresh:
        manifest = read_manifest(cache_dir)
        actual_sha = sha256_file(cache_path)
        if actual_sha != manifest["sha256"]:
            raise DataError(
                f"{cache_path} does not match the pinned SHA256 in {MANIFEST_FILE} "
                f"(manifest {manifest['sha256'][:12]}..., file {actual_sha[:12]}...). "
                "The cache was modified or rewritten by a different environment; results from "
                "it are not the pinned results. Delete it and re-run with refresh=True."
            )
        gaps = sorted(set(requested) - set(manifest["tickers"]))
        # Compare against the range that was REQUESTED when the snapshot was built, not against
        # its first/last observed bar. 2019-01-01 is a market holiday, so a snapshot fetched
        # from 2019-01-01 legitimately starts on 2019-01-02 — checking observed dates would
        # report that (and every year-boundary request) as a coverage failure.
        covers = manifest["requested_start"] <= start and manifest["requested_end_inclusive"] >= end
        if not gaps and covers:
            df = pd.read_parquet(cache_path, engine="pyarrow")
            return df.loc[str(start) : str(end), requested]
        raise DataError(
            "cached snapshot does not cover this request "
            f"(missing tickers: {gaps or 'none'}; snapshot covers "
            f"{manifest['requested_start']}..{manifest['requested_end_inclusive']}, "
            f"requested {start}..{end}). Re-run with refresh=True to rebuild the snapshot — "
            "and note that doing so re-pins every reported number."
        )

    download = downloader or _yfinance_download
    raw = download(requested, start, end)
    df = _validate_panel(
        raw,
        requested,
        min_coverage=min_coverage,
        max_ffill_days=max_ffill_days,
        edge_tolerance_rows=edge_tolerance_rows,
    )
    idx = pd.DatetimeIndex(pd.to_datetime(df.index))
    if idx.tz is not None:
        idx = idx.tz_localize(None)  # naive dates only: a tz-aware index breaks parquet round-trip equality
    df.index = idx
    df.index.name = "Date"
    _write_snapshot(df, cache_dir, start, end)
    return df


def log_prices(df: pd.DataFrame) -> pd.DataFrame:
    """Natural log of the price panel.

    Pairs work is done in log space: the hedge ratio then reads as a RETURN ratio (a 1% move
    in x maps to beta% in y) and is scale-free, so it doesn't drift just because one leg's
    price level changed. In raw price space the same beta means "shares of x per share of y",
    which quietly changes meaning as prices move apart over a multi-year sample.
    """
    if (df <= 0).to_numpy().any():
        raise DataError("non-positive prices — cannot take logs")
    return np.log(df)


def main() -> None:
    """Fetch and pin the full universe snapshot."""
    df = load_prices(refresh=True)
    manifest = read_manifest(DATA_DIR)
    print(f"cached {manifest['n_rows']} rows x {manifest['n_tickers']} tickers")
    print(f"  {manifest['first_date']} .. {manifest['last_date']}")
    print(f"  {DATA_DIR / CACHE_FILE}")
    print(f"  sha256 {manifest['sha256']}")
    print(df.iloc[:3, :4])


if __name__ == "__main__":
    main()
