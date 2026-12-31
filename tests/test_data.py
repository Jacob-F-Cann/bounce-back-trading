import logging
import os

import numpy as np
import pandas as pd
import pytest

from stockrec import data
from stockrec.config import Config

FIELDS = ["Open", "High", "Low", "Close", "Volume"]
CFG = Config()


def raw_frame(tickers, dates, empty=()):
    """Mimic `yf.download(..., group_by="ticker")`: columns (ticker, field)."""
    columns = pd.MultiIndex.from_product([tickers, FIELDS], names=["Ticker", "Price"])
    raw = pd.DataFrame(10.0, index=pd.DatetimeIndex(dates, name="Date"), columns=columns)
    for ticker in empty:
        raw[ticker] = np.nan
    return raw


@pytest.fixture
def fake_yf(monkeypatch):
    """Replace yf.download; set `empty`, `error`, `dates` or `flat` to change behaviour."""

    class Fake:
        calls: list = []
        empty: tuple = ()
        error = None
        flat = False
        dates = pd.bdate_range("2024-01-01", periods=3)

        def download(self, tickers, **kwargs):
            self.calls.append((list(tickers), kwargs))
            if self.error:
                raise self.error
            raw = raw_frame(tickers, self.dates, [t for t in self.empty if t in tickers])
            return raw[tickers[0]] if self.flat else raw

    fake = Fake()
    fake.calls = []
    monkeypatch.setattr(data.yf, "download", fake.download)
    return fake


def make_stale(path):
    os.utime(path, (0, 0))


def names(panel):
    return sorted(panel.index.get_level_values("ticker").unique())


def test_read_tickers(tmp_path):
    path = tmp_path / "t.txt"
    path.write_text("# header\n\n  aapl  \nMSFT # inline\nAAPL\nbrk-b#x\n   # indented\n")
    assert data.read_tickers(path) == ["AAPL", "MSFT", "BRK-B"]


def test_multi_ticker_contract_and_one_call(tmp_path, fake_yf):
    panel = data.load_prices(["AAA", "BBB"], CFG, tmp_path)
    assert names(panel) == ["AAA", "BBB", "SPY"]
    assert list(panel.columns) == data.COLUMNS
    assert (panel.dtypes == "float64").all()
    assert panel.index.names == ["date", "ticker"]
    assert panel.index.is_monotonic_increasing and panel.index.is_unique
    assert panel.index.levels[0].dtype == "datetime64[ns]"
    assert len(fake_yf.calls) == 1
    tickers, kwargs = fake_yf.calls[0]
    assert tickers == ["AAA", "BBB", "SPY"]
    assert kwargs == {
        "start": CFG.start,
        "auto_adjust": True,
        "group_by": "ticker",
        "progress": False,
    }


@pytest.mark.parametrize("flat", [False, True])
def test_single_ticker(tmp_path, fake_yf, flat):
    fake_yf.flat = flat
    panel = data.load_prices([], CFG, tmp_path)
    assert names(panel) == ["SPY"]
    assert len(panel) == 3


def test_nan_close_dropped(fake_yf):
    raw = raw_frame(["AAA"], fake_yf.dates)
    raw.loc[fake_yf.dates[1], ("AAA", "Close")] = np.nan
    assert len(data._to_panel(raw, ["AAA"])["AAA"]) == 2


def test_empty_ticker_skipped(tmp_path, fake_yf, caplog):
    fake_yf.empty = ("BAD",)
    with caplog.at_level(logging.WARNING):
        panel = data.load_prices(["AAA", "BAD"], CFG, tmp_path)
    assert names(panel) == ["AAA", "SPY"]
    assert "BAD" in caplog.text
    assert not list(tmp_path.rglob("BAD.parquet"))


def test_missing_benchmark_raises(tmp_path, fake_yf):
    fake_yf.empty = ("SPY",)
    with pytest.raises(ValueError, match="benchmark SPY"):
        data.load_prices(["AAA"], CFG, tmp_path)


def test_fresh_cache_avoids_second_download(tmp_path, fake_yf):
    first = data.load_prices(["AAA"], CFG, tmp_path)
    second = data.load_prices(["AAA"], CFG, tmp_path)
    assert len(fake_yf.calls) == 1
    pd.testing.assert_frame_equal(first, second)


def test_only_stale_tickers_redownloaded(tmp_path, fake_yf):
    data.load_prices(["AAA"], CFG, tmp_path)
    make_stale(tmp_path / f"from_{CFG.start}" / "AAA.parquet")
    data.load_prices(["AAA"], CFG, tmp_path)
    assert fake_yf.calls[1][0] == ["AAA"]


@pytest.mark.parametrize("failure", ["raises", "empty"])
def test_stale_file_used_when_download_fails(tmp_path, fake_yf, caplog, failure):
    first = data.load_prices(["AAA"], CFG, tmp_path)
    for path in tmp_path.rglob("*.parquet"):
        make_stale(path)
    if failure == "raises":
        fake_yf.error = RuntimeError("offline")
    else:
        fake_yf.empty = ("AAA", "SPY")
    with caplog.at_level(logging.WARNING):
        second = data.load_prices(["AAA"], CFG, tmp_path)
    assert "stale cache" in caplog.text
    pd.testing.assert_frame_equal(first, second)


def test_a_cache_with_another_start_is_not_reused(tmp_path, fake_yf):
    data.load_prices(["AAA"], Config(start="2022-01-01"), tmp_path)
    data.load_prices(["AAA"], CFG, tmp_path)
    assert [kwargs["start"] for _, kwargs in fake_yf.calls] == ["2022-01-01", CFG.start]


def test_cached_prices_never_download(tmp_path, fake_yf):
    with pytest.raises(ValueError, match="no saved prices in .* for: AAA, SPY"):
        data.read_cached_prices(["AAA"], Config(), tmp_path)
    assert not any(tmp_path.iterdir()) and not fake_yf.calls
    loaded = data.load_prices(["AAA"], Config(), tmp_path)
    calls = len(fake_yf.calls)
    os.utime(next(tmp_path.rglob("AAA.parquet")), (0, 0))  # however old
    pd.testing.assert_frame_equal(data.read_cached_prices(["AAA"], Config(), tmp_path), loaded)
    assert len(fake_yf.calls) == calls


def test_todays_bar_dropped(tmp_path, fake_yf):
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    fake_yf.dates = pd.DatetimeIndex([today - pd.Timedelta(days=1), today])
    panel = data.load_prices(["AAA"], CFG, tmp_path)
    assert list(panel.index.get_level_values("date").unique()) == [today - pd.Timedelta(days=1)]


@pytest.mark.network
def test_load_prices_live(tmp_path):
    prices = data.load_prices(["AAPL"], Config(start="2024-01-01"), tmp_path)
    assert set(prices.index.get_level_values("ticker")) == {"AAPL", "SPY"}
    assert prices["close"].gt(0).all() and len(prices) > 400
