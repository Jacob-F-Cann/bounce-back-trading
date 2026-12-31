import numpy as np
import pandas as pd
import pytest

from stockrec import trades
from stockrec.trades import Bars, Exits

DAYS = pd.bdate_range("2010-01-04", periods=8, name="date")
FLAT = [100.0] * 8


def make(open_=FLAT, low=FLAT, close=FLAT, other=FLAT, high=FLAT):
    """Bars of stock A, and of B, which opens and closes at `other`."""
    high = np.maximum.reduce([open_, close, low, high])
    tables = [open_, high, low, close, [1e6] * 8]
    return Bars(*(pd.DataFrame({"A": own, "B": other}, DAYS, dtype=float) for own in tables))


def run(bars, stop=90.0, signals=(0,), average=0.0, longest=99, target=None, **more):
    setups = pd.DataFrame({"ticker": "A", "signal": DAYS[list(signals)], "stop": stop})
    line = pd.DataFrame(average, DAYS, ["A", "B"], dtype=float)
    goal = None if target is None else pd.DataFrame(target, DAYS, ["A", "B"], dtype=float)
    return trades.simulate(setups, bars, Exits(longest, line, goal, **more))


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


def test_a_target_sells_at_its_price_or_at_a_higher_open():
    spike = [100, 100, 107, 100, 100, 100, 100, 100]
    trade = run(make(high=spike), target=105.0).iloc[0]
    assert (trade["reason"], trade["sold"]) == ("target", DAYS[2])
    assert trade["gross"] == pytest.approx(0.05)
    assert run(make(open_=spike), target=105.0).iloc[0]["gross"] == pytest.approx(0.07)


def test_the_stop_counts_when_a_day_touches_both():
    both = make(high=[100, 100, 107, *FLAT[3:]], low=[100, 100, 85, *FLAT[3:]])
    assert run(both, target=105.0).iloc[0]["reason"] == "stop"
    opened = make(open_=[100, 100, 107, *FLAT[3:]], low=[100, 100, 85, *FLAT[3:]])
    assert run(opened, target=105.0).iloc[0]["reason"] == "target"


def test_nothing_is_bought_at_or_above_its_target():
    assert run(make(), target=100.0).empty


def test_a_loss_sets_the_stop_from_the_price_paid():
    setups = pd.DataFrame({"ticker": ["A"], "signal": DAYS[:1], "loss": 0.1})
    bars = make(low=[100, 100, 100, 85, 100, 100, 100, 100])
    trade = trades.simulate(setups, bars, Exits(99)).iloc[0]
    assert trade["reason"] == "stop" and trade["gross"] == pytest.approx(-0.10)


PART = {"part": 0.25, "part_gain": 0.10}


def test_part_is_sold_at_its_gain_and_the_rest_later():
    # The gain is reached on day 2, then the close of day 3 is below the average.
    bars = make(
        high=[100, 100, 112, 100, 100, 100, 100, 100], close=[106, 106, 106, 104] + [104] * 4
    )
    trade = run(bars, average=105.0, **PART).iloc[0]
    assert (trade["reason"], trade["sold"]) == ("average", DAYS[4])
    assert trade["gross"] == pytest.approx(0.25 * 0.10)


def test_the_average_does_nothing_before_the_part_is_sold():
    bars = make(close=[106, 106, 106, 104, 104, 104, 104, 104])
    assert run(bars, average=105.0, longest=5, **PART).iloc[0]["reason"] == "time"


def test_the_rest_can_be_stopped_after_the_part_is_sold():
    later = make(high=[100, 100, 112, *FLAT[3:]], low=[100, 100, 100, 85, *FLAT[4:]])
    assert run(later, **PART).iloc[0]["gross"] == pytest.approx(0.25 * 0.10 - 0.75 * 0.10)
    # On one day, the part counts first only if the day opened at its gain.
    opened = make(open_=[100, 100, 112, *FLAT[3:]], low=[100, 100, 85, *FLAT[3:]])
    assert run(opened, **PART).iloc[0]["gross"] == pytest.approx(0.25 * 0.12 - 0.75 * 0.10)
    unsure = make(high=[100, 100, 112, *FLAT[3:]], low=[100, 100, 85, *FLAT[3:]])
    assert run(unsure, **PART).iloc[0]["gross"] == pytest.approx(-0.10)


def test_the_average_stock_is_weighted_like_the_parts():
    other = [100, 100, 100, 110, 121, 121, 121, 121]
    bars = make(high=[100, 100, 112, *FLAT[3:]], other=other)
    held = run(bars, longest=3, **PART).iloc[0]  # part on day 2, the rest at the open of day 4
    assert held["group"] == pytest.approx(0.75 * (1.05**2 - 1))
