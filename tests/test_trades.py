import numpy as np
import pandas as pd
import pytest

from stockrec import trades
from stockrec.trades import Bars

DAYS = pd.bdate_range("2010-01-04", periods=8, name="date")
FLAT = [100.0] * 8


def make(open_=FLAT, low=FLAT, close=FLAT, other=FLAT):
    """Bars of stock A, and of B, which opens and closes at `other`."""
    high = np.maximum(np.maximum(open_, close), low)
    tables = [open_, high, low, close, [1e6] * 8]
    return Bars(*(pd.DataFrame({"A": own, "B": other}, DAYS, dtype=float) for own in tables))


def run(bars, stop=90.0, signals=(0,), average=0.0, longest=99):
    setups = pd.DataFrame({"ticker": "A", "signal": DAYS[list(signals)], "stop": stop})
    line = pd.DataFrame(average, DAYS, ["A", "B"], dtype=float)
    return trades.simulate(setups, bars, line, longest)


def test_a_stop_sells_at_the_stop_price():
    low = [100, 100, 100, 85, 100, 100, 100, 100]
    trade = run(make(low=low)).iloc[0]
    assert (trade["bought"], trade["sold"]) == (DAYS[1], DAYS[3])
    assert trade["reason"] == "stop" and trade["days"] == 3
    assert trade["gross"] == pytest.approx(-0.10)


def test_a_gap_through_the_stop_sells_at_the_open():
    fall = [100, 100, 100, 80, 80, 80, 80, 80]
    trade = run(make(open_=fall, low=fall, close=fall)).iloc[0]
    assert trade["gross"] == pytest.approx(-0.20)


def test_a_stop_can_be_hit_on_the_day_of_buying():
    trade = run(make(low=[100, 85, 100, 100, 100, 100, 100, 100])).iloc[0]
    assert trade["sold"] == trade["bought"] == DAYS[1] and trade["days"] == 1


def test_a_close_below_the_average_sells_at_the_next_open():
    close = [100, 100, 110, 104, 104, 104, 104, 104]
    open_ = [100, 100, 100, 109, 103, 100, 100, 100]
    trade = run(make(open_=open_, close=close), average=105.0).iloc[0]
    assert trade["reason"] == "average" and trade["sold"] == DAYS[4]
    assert trade["gross"] == pytest.approx(0.03)


def test_the_average_does_nothing_until_a_close_was_above_it():
    assert run(make(), average=105.0, longest=5).iloc[0]["reason"] == "time"


def test_the_longest_hold_sells_at_the_next_open():
    trade = run(make(), longest=3).iloc[0]
    assert (trade["reason"], trade["sold"]) == ("time", DAYS[4])


def test_a_stop_at_the_open_does_not_come_before_a_planned_sale():
    fall = [100, 100, 100, 80, 80, 80, 80, 80]
    trade = run(make(open_=fall, low=fall, close=fall), longest=2).iloc[0]
    assert trade["reason"] == "time" and trade["gross"] == pytest.approx(-0.20)


def test_no_trade_opens_at_or_below_its_stop_or_without_a_price():
    assert run(make(), stop=100.0).empty
    assert run(make(open_=[100, np.nan, 100, 100, 100, 100, 100, 100])).empty


def test_one_trade_at_a_time_and_none_left_open():
    found = run(make(), signals=(0, 1, 4), longest=2)
    assert found["signal"].tolist() == [DAYS[0], DAYS[4]]
    assert run(make(), signals=(0, 4)).empty  # the first never ends


def test_a_missing_day_is_skipped():
    gap = [100, 100, np.nan, 100, 100, 100, 100, 100]
    trade = run(make(open_=gap, low=gap, close=gap), longest=4).iloc[0]
    assert trade["sold"] == DAYS[5]


def test_the_average_stock_is_measured_over_the_same_days():
    other = [100, 100, 100, 110, 121, 121, 121, 121]  # all of it overnight
    held = run(make(other=other), longest=3).iloc[0]
    # Bought on day 1 and sold at the open of day 4: B gained 10% twice and A nothing.
    assert held["group"] == pytest.approx(1.05**2 - 1)


def test_costs_are_paid_both_ways():
    table = pd.DataFrame({"gross": [0.0, 0.10], "group": [0.0, 0.04]})
    done = trades.add_results(table, cost_bps=10)
    assert done["net"].iloc[0] == pytest.approx(0.999 / 1.001 - 1)
    assert done["result"].iloc[1] == pytest.approx(1.1 * 0.999 / 1.001 - 1 - 0.04)
