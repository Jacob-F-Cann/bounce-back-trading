import numpy as np
import pandas as pd
import pytest

from stockrec import drift
from stockrec.synthetic import CONFIG
from stockrec.trades import Bars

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
    return drift.find_setups(bars, reports, rule, CONFIG)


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


def test_the_inputs_describe_the_jump_and_the_pause():
    bars = make(RISING)
    reports = pd.DataFrame({"ticker": "A", "date": DAYS[[20, JUMP]]})
    bars.close.iloc[21] = 104.0  # the earlier report's reaction
    bars.high.iloc[21], bars.open.iloc[21] = 105.0, 104.0
    found = drift.find_setups(bars, reports, drift.STRICT, CONFIG)
    row = drift.own_inputs(found, bars, reports).iloc[-1]
    assert row["rise"] == pytest.approx(0.05) and row["gap"] == pytest.approx(0.03)
    assert row["jump_volume"] == pytest.approx(2.0) and row["waited"] == 3
    assert row["kept"] == pytest.approx(6.5 / 5) and row["pullback"] == pytest.approx(1.5 / 105)
    assert row["to_stop"] == pytest.approx(106.5 / 102 - 1)
    assert row["past_reports"] == pytest.approx(0.04)
