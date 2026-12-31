"""Price ranges: inputs never look ahead, labels are right, and the comparison is fair."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from stockrec import range_search, ranges, synthetic
from stockrec.features import get_calendar, make_range_labels

BENCHMARK = synthetic.CONFIG.benchmark


@pytest.fixture(scope="module")
def prices():
    return synthetic.make_prices("noise")


@pytest.fixture(scope="module")
def vix(prices):
    dates = get_calendar(prices, BENCHMARK)
    return pd.Series(15 + 5 * np.sin(np.arange(len(dates)) / 40), index=dates)


@pytest.fixture(scope="module")
def filed(prices):
    return synthetic.make_earnings(prices)


def test_labels_cover_exactly_the_days_after_t(prices):
    labels = make_range_labels(prices, BENCHMARK, 5)
    close = np.log(prices["close"].xs("SYN_001", level="ticker"))
    row = labels.xs("SYN_001", level="ticker").iloc[300]
    days = close.diff().iloc[301:306]
    assert row["move"] == pytest.approx(days.sum())
    assert row["vol"] == pytest.approx(np.sqrt((days**2).mean() * 252))
    assert labels.xs("SYN_001", level="ticker").iloc[-5:].isna().all(axis=None)


@pytest.mark.parametrize("horizon", ranges.HORIZONS)
def test_inputs_do_not_change_when_later_prices_are_hidden(prices, vix, filed, horizon):
    full = ranges.range_inputs(prices, vix, filed, BENCHMARK, horizon)
    cut = get_calendar(prices, BENCHMARK)[600]
    earlier = prices[prices.index.get_level_values("date") <= cut]
    known = filed[filed["date"] <= cut]
    hidden = ranges.range_inputs(earlier, vix[:cut], known, BENCHMARK, horizon)
    assert len(hidden) and full["known"].any() and full["due"].any()
    pd.testing.assert_frame_equal(full.loc[:cut], hidden)


def test_fewer_dates_give_the_same_inputs(prices, vix, filed):
    every_day = ranges.range_inputs(prices, vix, filed, BENCHMARK, 5)
    weekly = ranges.range_inputs(prices, vix, filed, BENCHMARK, 5, every=5)
    assert len(weekly) < len(every_day) / 4
    pd.testing.assert_frame_equal(every_day.loc[weekly.index], weekly)


def test_a_fitted_model_holds_the_share_it_claims(prices, vix, filed):
    inputs = ranges.range_inputs(prices, vix, filed, BENCHMARK, 21)
    labels = make_range_labels(prices, BENCHMARK, 21).reindex(inputs.index).dropna()
    model = ranges.RangeModel(Ridge(), 21).fit(inputs.loc[labels.index], labels)
    made = model.predict(inputs.loc[labels.index])
    assert (made.diff(axis=1).iloc[:, 1:] >= 0).all(axis=None)
    for percent in ranges.RANGES:
        share = range_search.held(labels["move"], made, percent).mean()
        assert share == pytest.approx(percent / 100, abs=0.005)


def test_quantile_loss_is_lowest_at_the_true_ends():
    moves = pd.Series(np.random.default_rng(0).normal(0, 0.05, 20_000))
    right = ranges.make_ranges(pd.Series(0.05 * np.sqrt(252 / 5), moves.index), _bell(), 5)
    losses = [range_search.quantile_loss(moves, right * k).mean() for k in (0.7, 1.0, 1.4)]
    assert losses[1] < min(losses[0], losses[2])


def _bell():
    return range_search.BELL_CURVE


def test_no_outcome_of_the_training_rows_reaches_the_test(prices, vix, filed, monkeypatch):
    monkeypatch.setattr(range_search, "MIN_DOLLARS", 0.0)
    monkeypatch.setattr(range_search, "LAST_DAY", str(get_calendar(prices, BENCHMARK)[-1].date()))
    stocks = sorted(set(prices.index.get_level_values("ticker")) - {BENCHMARK})
    data = range_search.prepare(prices, vix, filed, stocks[:5], 21, synthetic.CONFIG)
    first_day = data.calendar[500]
    monkeypatch.setattr(range_search, "FIRST_DAY", first_day)
    seen = []
    predict = range_search._predict_block

    def spy(data, start, end, last_train):
        seen.append((start, last_train))
        return predict(data, start, end, last_train)

    monkeypatch.setattr(range_search, "_predict_block", spy)
    made = range_search.walk_forward(data, synthetic.CONFIG)
    assert all(last_train + data.horizon < start for start, last_train in seen)
    assert made.index.get_level_values("date").min() >= first_day
    assert list(made.columns.levels[0].sort_values()) == sorted(range_search.ORDER)

    own = data.own[data.inputs.index.get_indexer(made.index)]
    summary = range_search.summarise(data, made, own)
    assert summary.loc["rule", "gain_tstat"] != summary.loc["rule", "gain_tstat"]  # NaN: itself
    assert not all(range_search.marks(summary, "rule").values())


def test_prices_after_2017_are_cut_off(prices, vix, filed, monkeypatch):
    monkeypatch.setattr(range_search, "MIN_DOLLARS", 0.0)
    monkeypatch.setattr(range_search, "LAST_DAY", str(get_calendar(prices, BENCHMARK)[700].date()))
    data = range_search.prepare(prices, vix, filed, ["SYN_001"], 5, synthetic.CONFIG)
    assert data.calendar[-1] == pd.Timestamp(range_search.LAST_DAY)
    assert data.positions.max() + 5 <= 700


def test_the_simplest_model_near_the_best_is_chosen():
    loss = pd.Series(1.10, index=range_search.ORDER)
    loss["linear-own"], loss["network-wide"] = 1.003, 1.0
    table = loss.to_frame("loss")
    assert range_search.choose({5: table, 21: table}) == "linear-own"


def test_compare_reports_each_group_of_stocks(prices, vix, filed, monkeypatch):
    calendar = get_calendar(prices, BENCHMARK)
    monkeypatch.setattr(range_search, "MIN_DOLLARS", 0.0)
    monkeypatch.setattr(range_search, "FIRST_DAY", str(calendar[500].date()))
    monkeypatch.setattr(range_search, "LAST_DAY", str(calendar[-1].date()))
    bars = pd.DataFrame({column: vix for column in prices.columns})
    pairs = [calendar, [range_search.VIX]]
    bars.index = pd.MultiIndex.from_product(pairs, names=["date", "ticker"])
    stocks = sorted(set(prices.index.get_level_values("ticker")) - {BENCHMARK})
    groups = pd.Series(
        dict.fromkeys(stocks[-6:-3], "member") | dict.fromkeys(stocks[-3:], "former")
    )
    everything = pd.concat([prices, bars]).sort_index()
    out = range_search.compare(everything, filed, stocks[:-6], groups, synthetic.CONFIG)
    assert set(out.index.droplevel("model")) == {
        (horizon, group) for horizon in ranges.HORIZONS for group in ("own", "member", "former")
    }
    assert out["held_80"].between(0, 1).all()


def test_saved_results_say_what_the_app_says():
    results = range_search.read_results()
    summaries = {horizon: results.loc[horizon, "own"] for horizon in ranges.HORIZONS}
    assert range_search.choose(summaries) == "linear-own"
    assert all(range_search.marks(summaries[5], "linear-own").values())
    month = range_search.marks(summaries[21], "linear-own")
    assert [mark for mark, ok in month.items() if not ok] == ["clear gain"]
