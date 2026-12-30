import numpy as np
import pytest

from experiments.e04_market_volatility import VERSIONS, market_volatility
from stockrec.night import check_no_lookahead, make_history
from stockrec.synthetic import BENCHMARK, CONFIG, make_earnings, make_prices


def test_market_volatility_is_the_benchmarks_own_and_only_looks_back():
    prices = make_prices("jump", seed=0)
    last = prices.index.get_level_values("date").max()
    history = make_history(prices, make_earnings(prices, 0), last, CONFIG)
    table = market_volatility(history)
    closes = prices["close"].xs(BENCHMARK, level="ticker").sort_index()
    day = history.calendar[300]
    for days in (21, 63):
        returns = closes.pct_change().loc[:day].iloc[-days:]
        assert np.allclose(table.loc[day, f"market_vol_{days}"], returns.std() * np.sqrt(252))
    for version in VERSIONS.values():
        check_no_lookahead(version, history, CONFIG)
    assert table.loc[history.calendar[5]].isna().all(axis=None)
    assert VERSIONS["both"].raw == ("market_vol_21", "market_vol_63")
    assert pytest.approx(0) == table.groupby(level="date").std().max().max()
