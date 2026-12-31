import numpy as np
import pandas as pd
import pytest

from stockrec import dip
from stockrec.synthetic import CONFIG
from stockrec.trades import Bars

DAYS = pd.bdate_range("2010-01-04", periods=260, name="date")


def make(bottom=121.0, support=120.0, long_ago=80.0):
    """A stock that rose from `long_ago` to 140 and falls to `bottom` in the last ten days."""
    close = np.r_[np.full(100, long_ago), np.linspace(long_ago, 140, 100), np.full(50, 140.0)]
    close = np.r_[close, np.linspace(140, bottom, 11)[1:]]
    low = close - 0.5
    low[210] = support
    tables = [close, close + 0.5, low, close, np.full(260, 1e6)]
    return Bars(*(pd.DataFrame({"A": each}, DAYS) for each in tables))


def last_setup(bars, rule=dip.STRICT):
    found = dip.find_setups(bars, None, rule, CONFIG)
    return found[found["signal"] == DAYS[-1]]


def test_an_oversold_stock_near_support_with_its_stop_below():
    assert last_setup(make())["stop"].tolist() == [pytest.approx(120 * 0.96)]


@pytest.mark.parametrize("change", [{"support": 110.0}, {"support": 122.0}, {"long_ago": 139.0}])
def test_each_strict_condition_is_needed(change):
    assert last_setup(make(**change)).empty
    assert len(last_setup(make(**change), dip.BROAD)) == 1


def test_a_stock_that_did_not_fall_is_not_a_dip():
    assert last_setup(make(bottom=141.0), dip.BROAD).empty


def test_wilder_rsi_against_a_known_series():
    steps = pd.DataFrame({"A": [0.0] + [1.0, -1.0] * 100}).cumsum() + 50
    rsi = dip.wilder_rsi(steps)["A"]
    assert rsi.iloc[:13].isna().all()
    # Gains and losses alternate, so the latest one weighs slightly more.
    assert rsi.iloc[-1] == pytest.approx(100 * 13 / 27, abs=0.01)
    assert rsi.iloc[-2] == pytest.approx(100 * 14 / 27, abs=0.01)


def test_the_inputs_describe_the_fall():
    bars = make()
    found = dip.find_setups(bars, None, dip.STRICT, CONFIG)
    row = dip.own_inputs(found, bars, None).iloc[-1]
    assert row["rsi"] < 35 and row["fall"] == pytest.approx(121 / 140 - 1)
    assert row["to_support"] == pytest.approx(121 / 120 - 1)
    assert row["to_target"] > 0 and row["to_trend"] > 0
    assert row["fall_speed"] < 0 and row["worst_day"] < 0 and row["crowd_fall"] < 0
