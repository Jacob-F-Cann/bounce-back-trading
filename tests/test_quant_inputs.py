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


def test_shares_and_seasons(prices, table):
    for name in ("top_days_63", "down_share_63", "factor_own_share"):
        assert table[name].dropna().between(0, 1).all()
        assert table[name].notna().any()
    # The coming week of last year: the six trading days that follow this day one year ago.
    sizes = prices["close"].xs("SYN_001", level="ticker").pct_change().abs()
    day = 252 + 100  # only one earlier year is known here
    date = sizes.index[day]
    assert table.loc[(date, "SYN_001"), "season_max"] == pytest.approx(
        sizes.iloc[day - 251 : day - 245].max()
    )


def test_own_moves_vanish_when_all_stocks_move_together():
    dates = pd.bdate_range("2020-01-01", periods=400)
    shared = np.random.default_rng(0).normal(0, 0.01, len(dates))
    returns = pd.DataFrame({f"S{i}": shared * (i + 1) for i in range(8)}, index=dates)
    out = quant_inputs._factor_inputs(returns)
    assert out["factor_own_share"].iloc[-1].abs().max() < 1e-6
    assert (out["factor_own_vol"].iloc[-1] < 0.1 * returns.std()).all()
