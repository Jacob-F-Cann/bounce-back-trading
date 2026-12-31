import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from stockrec import breakout, dip, drift, setups
from stockrec import trade_models as models
from stockrec.config import FEATURES
from stockrec.synthetic import CONFIG, make_earnings, make_prices
from stockrec.trade_models import Picker, TradeData


def prepare(strategy, last_day):
    prices = make_prices("jump", seed=0)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(setups, "LAST_DAY", last_day)
        return models.prepare(strategy, prices, make_earnings(prices, 0), CONFIG)


@pytest.mark.parametrize("strategy", [drift, breakout, dip])
def test_hiding_later_prices_changes_no_input(strategy):
    long, short = (prepare(strategy, day) for day in ("2026-03-31", "2025-06-30"))
    both = short.broad.merge(long.broad[models.KEYS], on=models.KEYS)
    assert len(both) == len(short.broad) > 20
    expected = long.broad.merge(short.broad[models.KEYS], on=models.KEYS)
    names = models.input_columns("all", long.own)
    pd.testing.assert_frame_equal(both[names], expected[names])
    assert both[names].notna().any().all()


def test_the_input_groups():
    assert models.input_columns("price", ["a"]) == ["a", *FEATURES]
    assert len(models.input_columns("all", ["a"])) == 1 + 11 + 44
    with pytest.raises(ValueError, match="unknown inputs"):
        models.input_columns("other", [])


@pytest.fixture
def data():
    """Six years of trades in which `hint` partly decides the result."""
    rng = np.random.default_rng(0)
    calendar = pd.bdate_range("2009-01-01", "2016-12-30")
    days = np.sort(rng.choice(np.arange(len(calendar) - 20), 3000))
    table = pd.DataFrame({"ticker": "A", "signal": calendar[days], "sold": calendar[days + 10]})
    table["hint"] = rng.normal(size=3000)
    table["noise"], table["vol_63"], table["mom_12_1"] = rng.normal(size=(3, 3000))
    table["result"] = 0.02 * table["hint"] + rng.normal(0, 0.05, 3000)
    table["dear"], table["beat"] = table["result"] - 0.003, (table["result"] > 0).astype(int)
    return TradeData(table, table, ["hint", "noise"], calendar, 2011)


def test_models_learn_only_from_trades_that_ended_before_the_year(data):
    seen = []

    class Spy(LinearRegression):
        def fit(self, X, y):
            seen.append(data.broad.loc[X.index, "sold"].max())
            return super().fit(X, y)

    kept = models.keep_by_model(Picker("spy", Spy()), data, CONFIG)
    assert data.strict.loc[kept.index, "signal"].dt.year.min() == 2011
    assert len(seen) == 6
    for year, last in zip(range(2011, 2017), seen, strict=True):
        start = data.calendar.searchsorted(pd.Timestamp(year, 1, 1))
        assert data.calendar.get_loc(last) < start - CONFIG.embargo


@pytest.mark.parametrize(
    ("model", "target"), [(LinearRegression(), "result"), (LogisticRegression(), "beat")]
)
def test_a_planted_hint_is_found_and_passes(data, model, target):
    row = models.summarise(
        models.keep_by_model(Picker("m", model, target=target), data, CONFIG), data, CONFIG
    )
    assert row["gain"] == pytest.approx(0.016, abs=0.004)  # 0.02 times the mean upper half
    assert all(models.checks(row).values())


def test_noise_does_not_pass(data):
    noise = data._replace(own=["noise"])
    row = models.summarise(
        models.keep_by_model(Picker("m", LinearRegression()), noise, CONFIG), data, CONFIG
    )
    assert abs(row["tstat"]) < 2.5 and not all(models.checks(row).values())


def test_the_difference_is_counted_by_month():
    results = pd.Series([0.02, -0.01, 0.01, 0.0, 0.03, -0.02])
    kept = pd.Series([True, False] * 3)
    every = pd.Series(True, results.index)
    dates = pd.Series(pd.to_datetime(["2010-01-05", "2010-01-06"] * 3)) + pd.to_timedelta(
        np.repeat([0, 40, 80], 2), unit="D"
    )
    one = models.difference_tstat(results, kept, every, dates)

    def copies(series):
        return pd.concat([series] * 9, ignore_index=True)

    many = models.difference_tstat(*(copies(each) for each in (results, kept, every, dates)))
    assert one > 0 and many == pytest.approx(one)


def test_each_mark_can_fail():
    good = {"trades": 1000, "kept": 500, "kept_result": 0.01, "kept_dear": 0.005}
    good |= {"gain_early": 0.01, "gain_late": 0.01, "gain_worst_year_out": 0.01}
    good |= {"tstat": 2.5, "tstat_calm": 2.1, "tstat_strong": 2.2}
    assert all(models.checks(good).values())
    changes = [{"kept": 800}, {"kept_dear": -0.001}, {"gain_worst_year_out": -0.001}]
    for change in [*changes, {"tstat_calm": 1.9}, {"trades": 500, "kept": 250}]:
        assert sum(models.checks(good | change).values()) == 3


def test_every_try_is_saved_once(data, tmp_path):
    pickers = [Picker("a", LinearRegression()), Picker("b", LogisticRegression(), target="beat")]
    file = tmp_path / "tries.csv"
    first = models.run("drift", pickers[:1], data, CONFIG, results=file)
    both = models.run("drift", pickers, data, CONFIG, results=file)
    models.run("dip", pickers, data, CONFIG, results=file)
    assert first["name"].tolist() == ["a"] and set(both["name"]) == {"a", "b"}
    assert len(models.read_tries(file)) == 4


def test_the_experiment_file_loads():
    pickers = models.load_pickers("experiments/strategy_models.py")
    assert len(pickers) == 28
    assert {picker.target for picker in pickers} == {"beat", "result"}
