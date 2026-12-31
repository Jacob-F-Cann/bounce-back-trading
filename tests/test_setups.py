"""What must hold for every strategy of docs/STRATEGY_PLAN.md."""

import pandas as pd
import pytest

from stockrec import breakout, dip, drift, setups
from stockrec.synthetic import CONFIG, make_earnings, make_prices
from stockrec.trades import make_bars

STRATEGIES = [drift, breakout, dip]


@pytest.fixture(scope="module")
def market():
    prices = make_prices("jump", seed=0)
    return prices, make_earnings(prices, 0)


def find(strategy, prices, earnings, rule):
    bars = make_bars(prices, CONFIG.benchmark)
    known = (earnings, bars) if strategy is drift else (bars,)
    return strategy.find_setups(*known, rule, CONFIG)


@pytest.mark.parametrize("strictness", ["STRICT", "BROAD"])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_hiding_later_prices_changes_no_setup(market, strategy, strictness):
    prices, earnings = market
    rule = getattr(strategy, strictness)
    dates = prices.index.get_level_values("date")
    last = dates.unique()[len(dates.unique()) * 3 // 4]
    earlier = find(strategy, prices[dates <= last], earnings[earnings["date"] <= last], rule)
    everything = find(strategy, prices, earnings, rule)
    expected = everything[everything["signal"] <= last].reset_index(drop=True)
    assert len(earlier) > 0
    pd.testing.assert_frame_equal(earlier, expected)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_nothing_after_the_last_day_is_used(market, strategy, monkeypatch):
    assert setups.LAST_DAY == "2017-12-31"  # docs/STRATEGY_PLAN.md
    for module in (setups, drift):
        monkeypatch.setattr(module, "LAST_DAY", "2025-06-30")
    found = strategy.find_trades(*market, strategy.BROAD, CONFIG)
    assert len(found) and found["sold"].max() <= pd.Timestamp("2025-06-30")
    assert (found["bought"] > found["signal"]).all()


@pytest.mark.parametrize("strategy", [breakout, dip])
def test_strict_setups_are_part_of_the_broad_set(market, strategy):
    strict, broad = (find(strategy, *market, rule) for rule in (strategy.STRICT, strategy.BROAD))
    keys = ["ticker", "signal"]
    assert 0 < len(strict) < len(broad)
    assert len(strict.merge(broad, on=keys)) == len(strict)
