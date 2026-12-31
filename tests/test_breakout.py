import numpy as np
import pandas as pd
import pytest

from stockrec import breakout
from stockrec.synthetic import CONFIG
from stockrec.trades import Bars

DAYS = pd.bdate_range("2010-01-04", periods=200, name="date")
LAST = 199


def make(close=112.0, volume=2.0, base_low=105.0, old_high=110.0, before=80.0):
    """A stock that rises from `before`, rests for 25 days and closes the last day at `close`.

    Stocks B and C stay flat, so A is the strongest if it rose.
    """
    closes = np.full(200, 108.0)
    closes[:100] = before
    high, low = closes + 1, closes - 1
    high[150], low[185], closes[LAST] = old_high, base_low, close
    high[LAST] = close + 1
    traded = np.full(200, 1e6)
    traded[LAST] *= volume
    own = {"open": closes, "high": high, "low": low, "close": closes, "volume": traded}
    flat = {"open": 100, "high": 101, "low": 99, "close": 100, "volume": 1e6}
    return Bars(
        *(
            pd.DataFrame({"A": own[name], "B": flat[name], "C": flat[name]}, DAYS, dtype=float)
            for name in Bars._fields
        )
    )


def signals(bars, rule=breakout.STRICT):
    found = breakout.find_setups(bars, None, rule, CONFIG)
    return found.loc[found["ticker"] == "A", "signal"].tolist()


def test_a_close_above_the_old_high_out_of_a_narrow_base():
    assert signals(make()) == [DAYS[LAST]]


@pytest.mark.parametrize("change", [{"volume": 1.2}, {"base_low": 90.0}, {"before": 130.0}])
def test_each_strict_condition_is_needed(change):
    assert signals(make(**change)) == []
    assert signals(make(**change), breakout.BROAD)[-1:] == [DAYS[LAST]]


def test_the_close_must_pass_the_high_and_not_only_touch_it():
    assert signals(make(close=110.0)) == []


def test_a_base_that_is_too_deep_is_never_a_setup():
    assert DAYS[LAST] not in signals(make(base_low=80.0), breakout.BROAD)


def test_the_inputs_describe_the_base():
    bars = make()
    found = breakout.find_setups(bars, None, breakout.STRICT, CONFIG)
    row = breakout.own_inputs(found, bars, None).iloc[-1]
    assert row["base_depth"] == pytest.approx(1 - 105 / 109)
    assert row["base_length"] == LAST - 150  # days since the old high
    assert row["base_volume"] == pytest.approx(1.0) and row["volume_now"] == pytest.approx(2.0)
    assert row["above_high"] == pytest.approx(112 / 110 - 1)
    assert row["place_in_day"] == pytest.approx((112 - 107) / (113 - 107))
