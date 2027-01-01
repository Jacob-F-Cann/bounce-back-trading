import numpy as np
import pandas as pd
import pytest

from stockrec import market_states, recommend, synthetic
from stockrec.market_states import STATES, compare
from stockrec.market_states import market_states as states_of

DAYS = pd.bdate_range("2000-01-03", periods=900).as_unit("ns")


def close_with(swings):
    changes = np.random.default_rng(0).normal(size=len(DAYS)) * swings
    return pd.Series(100 * np.cumprod(1 + changes), index=DAYS)


def table(stormy_gain, n=200, seed=1):
    """Test dates in alternating half-years of calm and storm."""
    state = np.where(np.arange(n) // 25 % 2, "stormy", "calm")
    noise = np.random.default_rng(seed).normal(0, 0.02, n)
    values = 0.7 + noise + stormy_gain * (state == "stormy")
    return pd.DataFrame({"auc": values, "state": state}, index=DAYS[:n])


def test_states_follow_volatility():
    swings = np.where(np.arange(900) < 450, 0.005, 0.03)
    states = states_of(close_with(swings))
    assert set(states) <= set(STATES)
    storm = states.loc[DAYS[520] : DAYS[600]]  # before the storm becomes the usual
    assert (storm == "stormy").all()
    swings = np.where(np.arange(900) < 450, 0.03, 0.005)
    assert (states_of(close_with(swings)).loc[DAYS[520] : DAYS[600]] == "calm").all()


def test_states_use_only_the_past():
    close = close_with(np.full(900, 0.01))
    later = close.copy()
    later.iloc[600:] *= np.linspace(1, 3, 300)
    before = states_of(close).loc[: DAYS[599]]
    pd.testing.assert_series_equal(before, states_of(later).loc[: DAYS[599]])


def test_a_planted_difference_is_clear_and_none_is_not():
    planted = compare(table(0.05), "auc", 10)
    assert planted.clear and planted.low > 0
    assert planted.difference == pytest.approx(0.05, abs=0.01)
    assert not compare(table(0.0), "auc", 10).clear


def test_not_clear_when_the_halves_disagree_or_dates_are_few():
    rows = table(0.05)
    assert not compare(rows.iloc[:40], "auc", 10).clear  # 15 stormy dates
    rows.iloc[100:, 0] -= 0.06 * (rows["state"].iloc[100:] == "stormy")
    flipped = compare(rows, "auc", 10)
    assert flipped.first_half > 0 > flipped.second_half and not flipped.clear


@pytest.fixture(scope="module")
def measured():
    prices, cfg = synthetic.make_prices("jump"), synthetic.CONFIG
    filed = synthetic.make_earnings(prices)
    saved = recommend.score_past(prices, cfg, filed)
    last = saved["jump"].index.get_level_values("date").unique()[-10]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(market_states, "LAST_DAY", str(last.date()))
        yield market_states.daily_measures(prices, filed, saved, cfg), last


def test_measures_stop_at_the_last_day(measured):
    tables, last = measured
    assert set(tables) == {"jump", "risk"}
    for rows in tables.values():
        assert len(rows) and rows.index.max() < last  # outcomes need later prices
        assert rows["auc"].between(0, 1).all()
        assert rows["state"].isin(STATES).all()


def test_tables_to_save(measured):
    tables, _ = measured
    means = market_states.averages(tables)
    assert means.index.tolist() == [(m, s) for m in ("jump", "risk") for s in STATES]
    assert means.loc["jump", "dates"].sum() == len(tables["jump"])
    assert len(market_states.comparisons(tables)) == 4
