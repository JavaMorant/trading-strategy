"""Pinned tests for the data layer. No network — every download is an injected fake.

Two classes of property are pinned here:

  1. **The pin actually pins.** A snapshot is written, hashed, and refused if the bytes change;
     a cached snapshot is served without a second download; a request the snapshot cannot
     satisfy raises instead of silently rebuilding (which would re-pin every reported number).
  2. **Bad data is loud.** Missing ticker, late start, early end, thin coverage, a long
     interior hole, a non-positive price, too few rows. Each of these produces a backtest
     that runs cleanly and reports a fiction, so each must raise.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from stat_arb.data import (
    CACHE_FILE,
    MANIFEST_FILE,
    DataError,
    load_prices,
    log_prices,
    read_manifest,
    sha256_file,
)

PAIR = ["KO", "PEP", "XOM", "CVX"]
START, END = "2019-01-01", "2021-12-31"


def _load(tmp_path, downloader, tickers=PAIR, **kw):
    return load_prices(tickers, start=START, end=END, cache_dir=tmp_path, downloader=downloader, **kw)


# --------------------------------------------------------------------------- the pin


def test_first_run_downloads_writes_parquet_and_manifest(tmp_path, fake_downloader):
    df = _load(tmp_path, fake_downloader)

    assert len(fake_downloader.calls) == 1
    assert list(df.columns) == sorted(PAIR)
    assert len(df) == 757
    assert (tmp_path / CACHE_FILE).exists()

    manifest = read_manifest(tmp_path)
    assert manifest["tickers"] == sorted(PAIR)
    assert manifest["n_tickers"] == 4
    assert manifest["n_rows"] == len(df)
    assert manifest["requested_start"] == START
    assert manifest["requested_end_inclusive"] == END
    assert manifest["first_date"] == "2019-01-02"  # 2019-01-01 is a market holiday
    assert manifest["last_date"] == "2021-12-31"
    assert manifest["sha256"] == sha256_file(tmp_path / CACHE_FILE)
    assert "survivorship" in manifest["caveat"].lower()


def test_second_call_serves_from_cache_without_downloading(tmp_path, fake_downloader):
    first = _load(tmp_path, fake_downloader)
    second = _load(tmp_path, fake_downloader)
    assert len(fake_downloader.calls) == 1, "cache did not prevent a second download"
    pd.testing.assert_frame_equal(first, second)


def test_cache_can_serve_a_subset_of_its_tickers(tmp_path, fake_downloader):
    full = _load(tmp_path, fake_downloader)
    subset = _load(tmp_path, fake_downloader, tickers=["KO", "PEP"])
    assert len(fake_downloader.calls) == 1
    assert list(subset.columns) == ["KO", "PEP"]
    pd.testing.assert_frame_equal(subset, full[["KO", "PEP"]])


def test_modified_cache_file_raises_instead_of_serving_unpinned_data(tmp_path, fake_downloader):
    _load(tmp_path, fake_downloader)
    with open(tmp_path / CACHE_FILE, "ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(DataError, match="pinned SHA256"):
        _load(tmp_path, fake_downloader)


def test_manifest_sha_edited_by_hand_raises(tmp_path, fake_downloader):
    _load(tmp_path, fake_downloader)
    path = tmp_path / MANIFEST_FILE
    manifest = json.loads(path.read_text())
    manifest["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(DataError, match="pinned SHA256"):
        _load(tmp_path, fake_downloader)


def test_uncovered_request_raises_and_leaves_the_snapshot_intact(tmp_path, fake_downloader):
    _load(tmp_path, fake_downloader)
    pinned = json.loads((tmp_path / MANIFEST_FILE).read_text())

    with pytest.raises(DataError, match="refresh=True"):
        _load(tmp_path, fake_downloader, tickers=[*PAIR, "UNP"])
    with pytest.raises(DataError, match="refresh=True"):
        load_prices(PAIR, start="2018-01-01", end=END, cache_dir=tmp_path, downloader=fake_downloader)

    assert json.loads((tmp_path / MANIFEST_FILE).read_text()) == pinned
    assert len(fake_downloader.calls) == 1, "a failed request must not trigger a re-download"


def test_refresh_rebuilds_the_snapshot(tmp_path, fake_downloader):
    _load(tmp_path, fake_downloader)
    old_sha = read_manifest(tmp_path)["sha256"]

    df = _load(tmp_path, fake_downloader, tickers=[*PAIR, "UNP", "CSX"], refresh=True)
    assert len(fake_downloader.calls) == 2
    assert list(df.columns) == sorted([*PAIR, "UNP", "CSX"])
    manifest = read_manifest(tmp_path)
    assert manifest["n_tickers"] == 6
    assert manifest["sha256"] != old_sha
    assert manifest["sha256"] == sha256_file(tmp_path / CACHE_FILE)


def test_read_manifest_without_a_snapshot_raises(tmp_path):
    with pytest.raises(DataError, match="no manifest"):
        read_manifest(tmp_path)


def test_empty_ticker_list_raises(tmp_path, fake_downloader):
    with pytest.raises(DataError, match="no tickers"):
        _load(tmp_path, fake_downloader, tickers=[])


# --------------------------------------------------------------- bad data must be loud


def _downloader_returning(frame: pd.DataFrame):
    def download(tickers, start, end):
        return frame

    return download


def test_missing_ticker_raises(tmp_path, fake_downloader):
    frame = fake_downloader.frame[["KO", "PEP", "XOM"]]  # CVX silently absent
    with pytest.raises(DataError, match="no data returned"):
        _load(tmp_path, _downloader_returning(frame))


def test_series_starting_late_raises(tmp_path, fake_downloader):
    frame = fake_downloader.frame[PAIR].copy()
    frame.iloc[:10, frame.columns.get_loc("CVX")] = np.nan  # 98.7% coverage, but 10 rows late
    with pytest.raises(DataError, match="CVX: series starts 10 rows late"):
        _load(tmp_path, _downloader_returning(frame))


def test_series_ending_early_raises(tmp_path, fake_downloader):
    frame = fake_downloader.frame[PAIR].copy()
    frame.iloc[-10:, frame.columns.get_loc("PEP")] = np.nan
    with pytest.raises(DataError, match="PEP: series ends 10 rows early"):
        _load(tmp_path, _downloader_returning(frame))


def test_thin_coverage_raises(tmp_path, fake_downloader):
    frame = fake_downloader.frame[PAIR].copy()
    rng = np.random.default_rng(0)
    holes = rng.choice(len(frame), size=100, replace=False)
    frame.iloc[holes, frame.columns.get_loc("KO")] = np.nan
    with pytest.raises(DataError, match="KO: only"):
        _load(tmp_path, _downloader_returning(frame))


def test_long_interior_gap_raises_rather_than_being_filled(tmp_path, fake_downloader):
    # 10 consecutive missing days: coverage is still 98.7%, and both edges are intact, so only
    # the gap-length check catches it. Forward-filling would fabricate a flat spread across the
    # hole — i.e. fake mean-reversion exactly where the data is worst.
    frame = fake_downloader.frame[PAIR].copy()
    frame.iloc[300:310, frame.columns.get_loc("XOM")] = np.nan
    with pytest.raises(DataError, match=r"XOM: 10-day interior gap"):
        _load(tmp_path, _downloader_returning(frame))


def test_short_isolated_gap_is_forward_filled(tmp_path, fake_downloader):
    frame = fake_downloader.frame[PAIR].copy()
    col = frame.columns.get_loc("XOM")
    frame.iloc[300:302, col] = np.nan
    df = _load(tmp_path, _downloader_returning(frame))
    assert len(df) == 757, "a 2-day gap should be filled, not dropped"
    assert df["XOM"].iloc[300] == df["XOM"].iloc[299] == df["XOM"].iloc[301]
    assert not df.isna().to_numpy().any()


def test_non_positive_price_raises(tmp_path, fake_downloader):
    frame = fake_downloader.frame[PAIR].copy()
    frame.iloc[500, frame.columns.get_loc("KO")] = 0.0
    with pytest.raises(DataError, match="non-positive"):
        _load(tmp_path, _downloader_returning(frame))


def test_too_few_rows_raises(tmp_path, fake_downloader):
    frame = fake_downloader.frame[PAIR].iloc[:100]
    with pytest.raises(DataError, match="too short"):
        _load(tmp_path, _downloader_returning(frame))


def test_empty_download_raises(tmp_path):
    with pytest.raises(DataError, match="too short"):
        _load(tmp_path, _downloader_returning(pd.DataFrame(columns=PAIR)))


# ------------------------------------------------------------------------- log prices


def test_log_prices_matches_numpy_and_rejects_non_positive(prices):
    logged = log_prices(prices)
    assert np.allclose(logged.to_numpy(), np.log(prices.to_numpy()))
    assert list(logged.columns) == list(prices.columns)
    bad = prices.copy()
    bad.iloc[0, 0] = -1.0
    with pytest.raises(DataError, match="non-positive"):
        log_prices(bad)
