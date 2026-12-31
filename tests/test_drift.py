import numpy as np
import pandas as pd
import pytest

from stockrec import drift
from stockrec.synthetic import CONFIG, make_earnings, make_prices
from stockrec.trades import Bars, make_bars

DAYS = pd.bdate_range("2010-01-04", periods=70, name="date")
JUMP = 60


def make(after_close, after_low=None, open_=103.0, rise=1.05, volume=2.0):
    """A flat stock that jumps on day JUMP and then closes at `after_close`."""
    close = np.full(70, 100.0)
    close[JUMP] = 100 * rise
    close[JUMP + 1 :] = np.resize(after_close, 9)
    opens, high, low = close.copy(), close + 1, close - 1
    opens[JUMP], low[JUMP] = open_, min(open_, 100 * rise) - 1
    if after_low is not None:
        low[JUMP + 1 :] = np.resize(after_low, 9)
    traded = np.full(70, 1e6)
    traded[JUMP] *= volume
    return Bars(*(pd.DataFrame({"A": each}, DAYS) for each in (opens, high, low, close, traded)))


def find(bars, filed=JUMP, rule=drift.STRICT):
    reports = pd.DataFrame({"ticker": ["A"], "date": [DAYS[filed]]})
    return drift.find_setups(reports, bars, rule, CONFIG)


RISING = [106.0, 107, 106.5, 108, 109, 110, 111, 112, 113]


def test_the_first_lower_close_is_the_signal_and_the_jump_low_the_stop():
    setup = find(make(RISING)).iloc[0]
    assert (setup["jump"], setup["signal"]) == (DAYS[JUMP], DAYS[JUMP + 3])
    assert setup["stop"] == 102.0


def test_a_jump_counts_on_the_filing_day_and_the_next_only():
    bars = make(RISING)
    assert [len(find(bars, filed=JUMP - back)) for back in (-1, 0, 1, 2)] == [0, 1, 1, 0]


@pytest.mark.parametrize("change", [{"open_": 100.5}, {"rise": 1.03}, {"volume": 1.2}])
def test_each_strict_condition_is_needed(change):
    bars = make(RISING, **change)
    assert find(bars).empty
    assert len(find(bars, rule=drift.BROAD)) == 1


def test_a_close_below_the_jump_low_drops_the_setup():
    assert find(make([101.0])).empty


def test_no_pause_within_five_days_is_no_setup():
    assert find(make([106.0, 107, 108, 109, 110, 109, 109, 109, 109])).empty


def test_an_inside_day_is_a_pause():
    bars = make([105.5, 106, 107, 108, 109, 110, 111, 112, 113])
    bars.high.iloc[JUMP + 1], bars.low.iloc[JUMP + 1] = 105.8, 103.0
    assert find(bars)["signal"].tolist() == [DAYS[JUMP + 1]]


def test_small_stocks_are_left_out():
    bars = make(RISING)
    assert find(bars._replace(volume=bars.volume / 100)).empty


@pytest.fixture(scope="module")
def market():
    prices = make_prices("jump", seed=0)
    return prices, make_earnings(prices, 0)


@pytest.mark.parametrize("rule", [drift.STRICT, drift.BROAD])
def test_hiding_later_prices_changes_no_setup(market, rule):
    prices, earnings = market
    everything = drift.find_setups(earnings, make_bars(prices, CONFIG.benchmark), rule, CONFIG)
    dates = prices.index.get_level_values("date")
    last = dates.unique()[len(dates.unique()) // 2]
    known = make_bars(prices[dates <= last], CONFIG.benchmark)
    earlier = drift.find_setups(earnings[earnings["date"] <= last], known, rule, CONFIG)
    assert len(earlier) > 0
    expected = everything[everything["signal"] <= last].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier, expected)


def test_nothing_after_the_last_day_is_used(market, monkeypatch):
    assert drift.LAST_DAY == "2017-12-31"  # docs/STRATEGY_PLAN.md
    prices, earnings = market
    monkeypatch.setattr(drift, "LAST_DAY", "2025-06-30")
    found = drift.drift_trades(prices, earnings, drift.BROAD, CONFIG)
    assert len(found) and found["sold"].max() <= pd.Timestamp("2025-06-30")
    assert (found["bought"] > found["signal"]).all()
