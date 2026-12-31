import numpy as np
import pandas as pd
import pytest

from stockrec import extra_inputs as extra
from stockrec import night
from stockrec.synthetic import BENCHMARK, CONFIG, make_earnings, make_prices


@pytest.fixture(scope="module")
def history():
    prices = make_prices("jump", seed=0)
    last = prices.index.get_level_values("date").max()
    return night.make_history(prices, make_earnings(prices, 0), last, CONFIG)


@pytest.fixture(scope="module")
def table(history):
    return extra.extra_inputs(history, BENCHMARK)


def test_every_named_input_is_there_and_filled_in_after_two_years(history, table):
    names = [name for group in (extra.RANKED | extra.RAW).values() for name in group]
    assert table.columns.tolist() == names and len(set(names)) == len(names)
    late = table[table.index.get_level_values("date") >= history.calendar[600]]
    assert late.isna().mean().max() < 0.05
    assert (late.std() > 0).all()


def test_days_to_a_report_count_down_to_a_year_after_the_last_one(history, table):
    ticker = history.earnings["ticker"].iloc[0]
    own = table.xs(ticker, level="ticker")
    filed = history.calendar.searchsorted(
        history.earnings.loc[history.earnings["ticker"] == ticker, "date"]
    )
    expected = filed[2] + extra.YEAR
    assert own["to_yearly"].iloc[[expected - 5, expected - 1]].tolist() == [5, 1]
    assert own["days_since_report"].iloc[filed[3] + 1] == 0
    assert own["to_quarterly"].iloc[filed[3] + 1] == extra.QUARTER - 1


def test_last_reaction_spans_the_close_before_and_after_the_filing(history, table):
    ticker = history.earnings["ticker"].iloc[0]
    close = history.prices["close"].xs(ticker, level="ticker").sort_index()
    day = close.index.get_loc(history.features["since"].xs(ticker, level="ticker").eq(0).idxmax())
    actual = table.xs(ticker, level="ticker")["report_last"].iloc[day]
    assert actual == pytest.approx(abs(close.iloc[day] / close.iloc[day - 2] - 1))


def test_since_jump_and_counts_agree(table):
    known = table[table["jumps_252"].notna()]
    moved = known["since_jump"] < 21
    assert (known["jumps_21"][moved] >= 1).all()
    assert (known["jumps_21"][~moved] == 0).all()


def test_peers_are_the_stocks_that_move_together():
    draw = np.random.default_rng(0)
    groups = np.repeat([0, 1], 11)
    shared = draw.normal(0, 0.02, (300, 2))[:, groups]
    returns = pd.DataFrame(shared + draw.normal(0, 0.005, (300, 22)))
    weights, closeness = extra._peers(returns, 299)
    assert np.array_equal(weights.sum(axis=1), np.full(22, extra.N_PEERS))
    same_group = groups[:, None] == groups
    assert (weights[~same_group] == 0).all() and (np.diag(weights) == 0).all()
    assert (closeness > 0.8).all()


@pytest.mark.parametrize("day", [500, 777])
def test_later_prices_change_nothing(history, table, day):
    last = history.calendar[day]
    early = night.make_history(history.prices, history.earnings, last, CONFIG)
    expected = extra.extra_inputs(early, BENCHMARK)
    pd.testing.assert_frame_equal(table.loc[expected.index], expected)


def test_reports_of_a_stock_that_does_not_trade_yet_are_not_counted(history, table):
    ticker = history.earnings["ticker"].iloc[0]
    days = history.prices.index.get_level_values("date")
    hidden = (history.prices.index.get_level_values("ticker") == ticker) & (
        days < history.calendar[700]
    )
    last = history.calendar[-1]
    listed_late = night.make_history(history.prices[~hidden], history.earnings, last, CONFIG)
    others = history.earnings[history.earnings["ticker"] != ticker]
    without = night.make_history(history.prices[~hidden], others, last, CONFIG)
    before = history.calendar[600]
    counts = [
        extra.extra_inputs(each, BENCHMARK).loc[before, "crowd_reported"].iloc[0]
        for each in (listed_late, without)
    ]
    assert counts[0] == counts[1]
