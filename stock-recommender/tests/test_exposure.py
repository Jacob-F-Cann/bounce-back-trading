import numpy as np
import pandas as pd
import pytest

from stockrec import exposure, synthetic

WEEKS = exposure.WEEKS


@pytest.fixture(scope="module")
def close():
    prices = synthetic.make_prices("jump", n_tickers=3)
    prices = pd.concat([prices, synthetic.make_extra_prices(prices)])
    return prices["close"].unstack()


def factor_returns(rng, columns):
    """Independent weekly returns of the yardsticks and `columns`."""
    names = [*exposure.YARDSTICKS.values(), *columns]
    return pd.DataFrame(rng.normal(0, 0.02, (WEEKS, len(names))), columns=names)


def test_weeks_are_counted_back_from_the_last_day():
    close = pd.DataFrame({"A": np.arange(1.0, 14.0)})
    np.testing.assert_allclose(exposure.weekly_returns(close)["A"], [np.nan, 8 / 3 - 1, 13 / 8 - 1])
    overlapping = exposure.overlapping_returns(close)["A"]
    assert overlapping.iloc[-1] == 13 / 8 - 1 and overlapping.iloc[-2] == 12 / 7 - 1


def test_a_year_of_prices_is_needed(close):
    returns = exposure.weekly_returns(close.assign(FLAT=1.0))
    assert set(returns) - set(exposure.with_enough_history(returns)) == {"SYN_NEW", "FLAT"}


def test_groups_hold_names_that_move_together_or_against_each_other():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 3))
    noise = rng.normal(0, 0.3, (500, 6))
    names = {"A": 0, "ALONE": 1, "B": 0, "INVERSE": 0, "X": 2, "Y": 2}
    returns = pd.DataFrame(base[:, list(names.values())] + noise, columns=list(names))
    returns["INVERSE"] *= -1
    groups = exposure.group_names(returns)
    assert groups["group"].to_dict() == {"A": 1, "B": 1, "INVERSE": 1, "X": 2, "Y": 2, "ALONE": 3}
    assert groups.loc["INVERSE", "link"] < -0.8 and groups.loc["X", "link"] > 0.8
    assert np.isnan(groups.loc["ALONE", "link"])
    assert exposure.group_names(returns[["A"]])["group"].tolist() == [1]


def test_separate_bets_counts_unrelated_names():
    rng = np.random.default_rng(0)
    own = pd.DataFrame(rng.normal(size=(5000, 4)))
    assert exposure.separate_bets(own) == pytest.approx(4, abs=0.05)
    copies = pd.concat([own[0], own[0], -own[0], own[1]], axis=1, keys=list("ABCD"))
    assert exposure.separate_bets(copies) == pytest.approx(16 / 10, abs=0.02)


def test_planted_links_are_recovered(close):
    table = exposure.sensitivities(exposure.weekly_returns(close), synthetic.YARDSTICKS)
    table = table.set_index(["ticker", "yardstick"])
    assert not set(synthetic.YARDSTICKS.values()) & set(table.index.get_level_values("ticker"))
    names = {ticker: name for name, ticker in synthetic.YARDSTICKS.items()}
    for ticker, loadings in synthetic.EXTRA_LOADINGS.items():
        if ticker == "SYN_NEW":
            continue
        for yardstick, planted in loadings.items():
            row = table.loc[(ticker, names[yardstick])]
            assert row["clear"] and row["low"] < planted < row["high"]


def test_technology_is_measured_beyond_the_market():
    rng = np.random.default_rng(0)
    returns = factor_returns(rng, [])
    returns["FUND"] = 0.4 * returns["SPY"] + 0.6 * returns["QQQ"]
    table = exposure.sensitivities(returns, exposure.YARDSTICKS).set_index("yardstick")
    assert table.loc["Market", "per_point"] == pytest.approx(1.0)
    assert table.loc["Tech", "per_point"] == pytest.approx(0.6)
    assert table["explained"].iloc[0] == pytest.approx(1.0)


def test_unrelated_names_rarely_show_a_link():
    rng = np.random.default_rng(0)
    returns = factor_returns(rng, [f"N{i}" for i in range(500)])
    share = exposure.sensitivities(returns, exposure.YARDSTICKS)["clear"].mean()
    assert 0.005 < share < 0.017  # 1% is intended


def test_missing_yardsticks_are_left_out(close):
    returns = exposure.weekly_returns(close.drop(columns=["SYN_TECH", "SYN_GOLD"]))
    found = exposure.sensitivities(returns, synthetic.YARDSTICKS)["yardstick"].unique()
    assert list(found) == ["Market", "Bonds", "USD", "Bitcoin"]
