"""Shared test fixtures.

The unit suite NEVER touches the network. Everything that needs prices reads
`tests/fixtures/prices_fixture.csv` — a real, committed slice of the pinned snapshot (see
`tests/fixtures/README.md` for provenance). Real data rather than synthetic, because the
end-to-end test's job is to show what the cointegration module actually says about actual
KO/PEP and XOM/CVX prices, and synthetic data would let us assert whatever we wanted.

The one test that downloads is marked `network` and deselected by default (see pyproject).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

FIXTURE_CSV = Path(__file__).parent / "fixtures" / "prices_fixture.csv"


def load_fixture_prices() -> pd.DataFrame:
    """The committed price slice. `float_precision="round_trip"` is load-bearing: pandas'
    default CSV float parser is not correctly-rounded, so without it the fixture comes back
    ~1e-14 off and every pinned p-value below becomes a coin flip at the last digit.
    """
    df = pd.read_csv(FIXTURE_CSV, index_col="Date", parse_dates=True, float_precision="round_trip")
    df.index = pd.DatetimeIndex(df.index, name="Date")
    return df


@pytest.fixture(scope="session")
def prices() -> pd.DataFrame:
    return load_fixture_prices()


@pytest.fixture
def fake_downloader():
    """A `Downloader` that returns a slice of the fixture and counts its calls, so tests can
    assert the cache actually prevented a download rather than assuming it.
    """

    class Fake:
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], str, str]] = []
            self.frame = load_fixture_prices()

        def __call__(self, tickers: list[str], start: str, end: str) -> pd.DataFrame:
            self.calls.append((list(tickers), start, end))
            return self.frame.loc[str(start) : str(end), [t for t in tickers if t in self.frame.columns]]

    return Fake()
