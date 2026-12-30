import numpy as np
import pandas as pd
import pytest

from stockrec import data, demo, exposure
from stockrec.synthetic import make_prices


@pytest.fixture(scope="module")
def prices():
    return demo.make_prices()


def test_same_schema_as_other_prices(prices):
    other = make_prices("noise", n_tickers=2)
    assert list(prices.columns) == list(other.columns)
    assert prices.index.names == other.index.names and prices.index.is_unique
    assert (prices["low"] <= prices[["open", "close"]].min(axis=1)).all()
    assert (prices["high"] >= prices[["open", "close"]].max(axis=1)).all()
    pd.testing.assert_frame_equal(prices, demo.make_prices())


def test_real_tickers_with_plausible_prices(prices):
    universe = data.read_tickers("universe.txt")
    assert set(demo.STOCKS) <= set(universe) and set(demo.STARTING_WATCHLIST) <= set(demo.STOCKS)
    assert not set(demo.LINKED) & set(universe)
    close = prices["close"].unstack()
    for ticker, stock in demo.STOCKS.items():
        assert close[ticker].tail(252).median() == pytest.approx(stock.price)
    assert (close.iloc[-1] / close.iloc[0]).between(0.25, 5).all()  # how SEED was chosen
    yearly = close.pct_change().std() * 252**0.5
    assert yearly["KO"] < yearly["AAPL"] < yearly["TSLA"]


def test_jumps_come_the_day_after_a_filing(prices):
    moves = prices["close"].unstack().pct_change().abs()
    filed = demo.make_earnings()
    after, usual = [], []
    for ticker, dates in filed.groupby("ticker")["date"]:
        days = moves.index.get_indexer(dates)
        days = days[days < len(moves) - 1] + 1
        after.append(moves[ticker].iloc[days].mean())
        usual.append(moves[ticker].median())
    assert (np.array(after) > 2 * np.array(usual)).mean() > 0.8


def test_every_yardstick_and_linked_name_has_prices(prices):
    extra = demo.make_extra_prices(prices).index.get_level_values("ticker").unique()
    expected = {*exposure.YARDSTICKS.values(), *demo.LINKED} - {demo.BENCHMARK}
    assert set(extra) == expected
