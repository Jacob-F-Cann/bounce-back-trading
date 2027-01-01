"""The inputs after published quant strategies: right values, and nothing from the future."""

import numpy as np
import pandas as pd
import pytest

from stockrec import night, quant_inputs
from stockrec.synthetic import CONFIG, make_earnings, make_prices

SPY = CONFIG.benchmark


@pytest.fixture(scope="module")
def prices():
    return make_prices("noise")


@pytest.fixture(scope="module")
def vix(prices):
    dates = prices.xs(SPY, level="ticker").index
    return pd.Series(np.linspace(10, 40, len(dates)), index=dates)


def inputs_until(prices, vix, day):
    history = night.make_history(prices, make_earnings(prices, 0), day, CONFIG)
    return quant_inputs.quant_inputs(history, SPY, vix)


@pytest.fixture(scope="module")
def table(prices, vix):
    return inputs_until(prices, vix, "2100-01-01")


def test_hiding_later_prices_changes_nothing(prices, vix, table):
    dates = table.index.get_level_values("date").unique()
    for share in (0.5, 0.8):
        day = dates[int(len(dates) * share)]
        pd.testing.assert_frame_equal(inputs_until(prices, vix, day), table.loc[:day])


def test_own_moves_leave_out_the_market(prices, table):
    close = prices["close"].unstack("ticker")
    returns = close.pct_change(fill_method=None).iloc[-63:]
    last = table.loc[table.index.get_level_values("date").max()]
    link = returns.drop(columns=SPY).corrwith(returns[SPY])
    # The share of a stock's volatility left over is close to sqrt(1 - correlation squared).
    rough = np.sqrt(1 - link**2)
    assert (last["own_share"] - rough).abs().max() < 0.1


def test_trend_and_vix_values(prices, vix, table):
    day = table.index.get_level_values("date").max()
    close = prices["close"].xs("SYN_001", level="ticker")
    vol = close.pct_change().iloc[-63:].std()
    expected = np.log(close.iloc[-1] / close.iloc[-22]) / (vol * np.sqrt(21))
    assert table.loc[(day, "SYN_001"), "trend_21"] == pytest.approx(expected)
    spy = prices["close"].xs(SPY, level="ticker").pct_change().iloc[-21:].std() * np.sqrt(252)
    premium = np.log(vix.iloc[-1] / 100) - np.log(spy)
    assert np.allclose(table.loc[day, "vix_premium"], premium)
    assert table["trend_clean"].dropna().between(0, 1 + 1e-9).all()


def test_season_is_the_coming_week_of_last_year(prices, table):
    # The coming week of last year: the six trading days that follow this day one year ago.
    sizes = prices["close"].xs("SYN_001", level="ticker").pct_change().abs()
    day = 252 + 100  # only one earlier year is known here
    date = sizes.index[day]
    assert table.loc[(date, "SYN_001"), "season_max"] == pytest.approx(
        sizes.iloc[day - 251 : day - 245].max()
    )


def test_expected_volatility_keeps_reports_apart():
    """A stock that moves 1% a day, and 10% on both days of a yearly report."""
    days = np.arange(700)
    since = pd.DataFrame({"A": (days - 100) % 252}, dtype="float64").where(days[:, None] >= 100)
    reaction = since["A"].eq(0) | since["A"].shift(-1).eq(0)
    returns = pd.DataFrame({"A": np.where(reaction, 0.10, 0.01)})
    found = {
        name: table["A"] for name, table in quant_inputs._expected_inputs(returns, since).items()
    }
    # Reports react on days 352 and 604. On day 603 nobody knows yet that the jump is a report.
    assert found["quiet_252"][604:].to_numpy() == pytest.approx(0.01)
    assert found["quiet_63"][606] == pytest.approx(0.01)
    with_report = np.sqrt((19 * 0.01**2 + 2 * 0.10**2) / 21)
    # The month after day t holds the closes from t+2 to t+22.
    due = np.isclose(found["expected_252"][400:640], with_report)
    assert np.flatnonzero(due).tolist() == list(range(604 - 22 - 400, 604 - 1 - 400))
    # The week after day t holds the closes from t+2 to t+6, give or take three days.
    with_report = np.sqrt((3 * 0.01**2 + 2 * 0.10**2) / 5)
    due = np.isclose(found["week_252"][400:640], with_report)
    days_due = [day for day in range(604 - 9, 604 + 2) if day != 603]  # see above
    assert (np.flatnonzero(due) + 400).tolist() == days_due
