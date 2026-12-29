import numpy as np
import pandas as pd
import pytest

from stockrec.synthetic import make_earnings, make_headlines, make_prices


@pytest.fixture(scope="module")
def noise():
    return make_prices("noise")


@pytest.fixture(scope="module")
def signal():
    return make_prices("signal")


def test_schema(noise):
    assert list(noise.columns) == ["open", "high", "low", "close", "volume"]
    assert (noise.dtypes == "float64").all()
    assert noise.index.names == ["date", "ticker"]
    assert noise.index.is_monotonic_increasing and noise.index.is_unique
    dates, tickers = noise.index.levels
    assert dates.dtype == "datetime64[ns]" and dates.tz is None
    assert len(dates) == 1500 and dates[-1] == pd.Timestamp("2024-12-31")
    assert (dates.day_of_week < 5).all()
    assert list(tickers) == [*[f"SYN_{i:03d}" for i in range(1, 41)], "SYN_MKT"]
    assert len(noise) == 1500 * 41


def test_noise_and_signal_are_unchanged(noise, signal):
    for prices, last in [(noise, 69.29405969368302), (signal, 41.45523525833508)]:
        close = prices.xs("SYN_040", level="ticker")["close"]
        assert close.iloc[-1] == pytest.approx(last, rel=1e-9)


def test_risk_mode_is_well_formed(noise):
    risk = make_prices("risk")
    assert risk.index.equals(noise.index) and list(risk.columns) == list(noise.columns)
    assert (risk.dtypes == "float64").all()
    assert np.isfinite(risk.to_numpy()).all() and (risk > 0).all().all()
    assert (risk["high"] >= risk[["open", "close"]].max(axis=1)).all()
    assert (risk["low"] <= risk[["open", "close"]].min(axis=1)).all()


def test_seeds():
    a = make_prices("signal", n_tickers=3, n_days=100, seed=1)
    pd.testing.assert_frame_equal(a, make_prices("signal", n_tickers=3, n_days=100, seed=1))
    assert not a.equals(make_prices("signal", n_tickers=3, n_days=100, seed=2))


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        make_prices("trend")


@pytest.mark.parametrize("mode", ["noise", "signal"])
def test_ohlcv_consistent(mode, request):
    p = request.getfixturevalue(mode)
    assert np.isfinite(p.to_numpy()).all()
    assert (p > 0).all().all()
    assert (p["high"] >= p[["open", "close"]].max(axis=1)).all()
    assert (p["low"] <= p[["open", "close"]].min(axis=1)).all()
    assert (p["close"] * p["volume"] > 1e7).mean() > 0.95


def signal_correlation(prices):
    """Correlation of lagged, ticker-demeaned log volume with return minus market."""
    close = prices["close"].unstack()
    returns = close.pct_change()
    excess = returns.drop(columns="SYN_MKT").sub(returns["SYN_MKT"], axis=0)
    log_volume = np.log(prices["volume"].unstack().drop(columns="SYN_MKT"))
    proxy = (log_volume - log_volume.mean()).shift(1)
    pairs = pd.DataFrame({"x": proxy.stack(), "y": excess.stack()}).dropna()
    return pairs["x"].corr(pairs["y"])


def test_planted_signal(noise, signal):
    assert signal_correlation(signal) > 0.05
    assert abs(signal_correlation(noise)) < 0.02


def test_headlines():
    asof = pd.Timestamp("2024-12-31")
    tickers = [f"SYN_{i:03d}" for i in range(1, 41)]
    news = make_headlines(tickers, asof)
    assert list(news.columns) == ["ticker", "published", "title", "publisher", "url"]
    assert str(news["published"].dtype) == "datetime64[ns, UTC]"
    assert isinstance(news.index, pd.RangeIndex)
    end = asof.tz_localize("UTC")
    assert news["published"].between(end - pd.Timedelta(days=10), end).all()
    assert news["title"].str.startswith("[SYNTHETIC] ").all()
    assert (news["publisher"] == "synthetic").all()
    assert news["url"].is_unique
    assert news.groupby("ticker").size().max() <= 6
    assert set(news["ticker"]) <= set(tickers)
    pd.testing.assert_frame_equal(news, make_headlines(tickers, asof))


def test_no_headlines_keeps_schema():
    empty = make_headlines([], pd.Timestamp("2024-12-31"))
    assert empty.empty
    assert str(empty["published"].dtype) == "datetime64[ns, UTC]"


def test_jump_mode_shocks_the_days_after_the_filings():
    prices = make_prices("jump", seed=3)
    filed = make_earnings(prices, seed=3)
    assert prices.index.get_level_values("date").max() == pd.Timestamp("2026-12-31")
    returns = prices["close"].unstack().pct_change().abs()
    after = []
    for ticker, dates in filed.groupby("ticker")["date"]:
        pos = returns.index.get_indexer(dates) + 1
        after.extend(returns[ticker].iloc[pos[pos < len(returns)]])
        assert 55 <= np.diff(returns.index.get_indexer(dates)).mean() <= 70  # quarterly
    assert np.mean(after) > 2 * returns.drop(columns="SYN_MKT").stack().mean()
    pd.testing.assert_frame_equal(filed, make_earnings(prices, seed=3))
    assert not filed.equals(make_earnings(prices, seed=4))
