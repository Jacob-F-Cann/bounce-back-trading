import numpy as np
import pandas as pd
import pytest

from stockrec.currency import in_canadian_dollars, listed_in


@pytest.mark.parametrize(
    ("ticker", "expected"),
    [
        ("RY.TO", "CAD"),
        ("JUGR.V", "CAD"),
        ("BTC-CAD", "CAD"),
        ("AAPL", "USD"),
        ("BRK-B", "USD"),
        ("BTC-USD", "USD"),
        ("GC=F", "USD"),
        ("^DJI", "USD"),
        ("^GSPTSE", None),
        ("SAP.DE", None),
        ("EURUSD=X", None),
    ],
)
def test_currency_of_a_symbol(ticker, expected):
    assert listed_in(ticker) == expected


def test_only_us_prices_are_converted():
    dates = pd.bdate_range("2026-01-05", periods=3)
    close = pd.DataFrame(
        {"AAPL": [100.0, 100, 110], "RY.TO": [50.0, 51, 52], "SAP.DE": 1.0, "CAD=X": 1.4},
        index=dates,
    )
    rate = pd.Series([np.nan, 1.4, 1.5], index=dates, name="CAD=X")
    out = in_canadian_dollars(close, rate)
    assert list(out) == ["AAPL", "RY.TO", "CAD=X"]
    np.testing.assert_allclose(out["AAPL"], [np.nan, 140, 165])
    pd.testing.assert_series_equal(out["RY.TO"], close["RY.TO"])
    pd.testing.assert_series_equal(out["CAD=X"], close["CAD=X"])
