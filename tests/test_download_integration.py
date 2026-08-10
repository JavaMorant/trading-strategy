"""Opt-in integration test: the ONLY test that touches the network.

Deselected by default (`addopts = -m "not network"` in pyproject). Run it deliberately:

    uv run pytest -m network

It exists because everything else fakes the downloader, so nothing else would notice if
yfinance changed its column layout, renamed a field, or started returning tz-aware
timestamps. It is not part of the green-suite contract — a failure here means the upstream
API moved (or dividend back-adjustment rewrote history, see `data.py`), not that the strategy
is wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from stat_arb.data import CACHE_FILE, load_prices, read_manifest, sha256_file

pytestmark = pytest.mark.network


def test_live_download_of_a_known_pair(tmp_path):
    df = load_prices(
        ["KO", "PEP"], start="2019-01-01", end="2021-12-31", cache_dir=tmp_path, refresh=True
    )

    assert list(df.columns) == ["KO", "PEP"]
    assert len(df) == 757, "2019-01-02..2021-12-31 is 757 NYSE sessions"
    assert str(df.index[0].date()) == "2019-01-02"
    assert str(df.index[-1].date()) == "2021-12-31", "`end` is INCLUSIVE here, unlike yfinance's"
    assert df.index.tz is None
    assert not df.isna().to_numpy().any()
    assert (df > 0).to_numpy().all()

    manifest = read_manifest(tmp_path)
    assert manifest["tickers"] == ["KO", "PEP"]
    assert manifest["n_rows"] == len(df)
    assert manifest["sha256"] == sha256_file(tmp_path / CACHE_FILE)


def test_live_prices_are_close_to_the_committed_fixture(tmp_path, prices):
    """The fixture is a real slice of a real snapshot, not hand-made numbers.

    Tolerance is deliberately loose (1%): adjusted closes are revised downward across the
    whole history every time one of these names pays a dividend, so exact equality would fail
    on schedule. A LARGE drift means the fixture is stale enough to re-cut; a small one is the
    data source behaving exactly as documented.
    """
    live = load_prices(
        list(prices.columns),
        start="2019-01-01",
        end="2021-12-31",
        cache_dir=tmp_path,
        refresh=True,
    )
    assert list(live.columns) == list(prices.columns)
    assert len(live) == len(prices)
    rel = np.abs(live.to_numpy() / prices.to_numpy() - 1.0)
    assert rel.max() < 0.01, f"fixture drifted {rel.max():.2%} from live — re-cut it if this grows"
