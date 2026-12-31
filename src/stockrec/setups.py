"""What the three strategies of docs/STRATEGY_PLAN.md share: drift.py, breakout.py and dip.py.

Each has STRICT and BROAD rules, FIRST_SCORED, find_setups, exits and own_inputs.
"""

import numpy as np
import pandas as pd

from stockrec.config import Config
from stockrec.trades import Bars, make_bars, simulate

FIRST_DAY = "2006-01-01"  # results are reported from here
LAST_DAY = "2017-12-31"  # later prices are cut off before anything is calculated
USUAL_VOLUME = 50  # days


def known_bars(prices: pd.DataFrame, cfg: Config) -> Bars:
    """The stocks' daily prices up to LAST_DAY."""
    return make_bars(prices[prices.index.get_level_values("date") <= LAST_DAY], cfg.benchmark)


def traded_enough(bars: Bars, cfg: Config) -> pd.DataFrame:
    """True where a stock's average daily trading over 21 days is large enough to buy."""
    return (bars.close * bars.volume).rolling(21).mean() >= cfg.min_dollar_vol


def times_usual_volume(bars: Bars) -> pd.DataFrame:
    """The day's volume against the average of the days before."""
    return bars.volume / bars.volume.shift(1).rolling(USUAL_VOLUME).mean()


def busy(bars: Bars, times: float) -> pd.DataFrame:
    """True where the day's volume is at least `times` the usual."""
    return bars.volume >= times * bars.volume.shift(1).rolling(USUAL_VOLUME).mean()


def list_setups(found: pd.DataFrame, **columns: pd.DataFrame | float) -> pd.DataFrame:
    """One row per True in `found`: ticker, signal, and each column's value there."""
    days, stocks = np.nonzero(found.to_numpy())
    values = {
        name: table.to_numpy()[days, stocks] if isinstance(table, pd.DataFrame) else table
        for name, table in columns.items()
    }
    return pd.DataFrame({"ticker": found.columns[stocks], "signal": found.index[days], **values})


def values_at(table: pd.DataFrame, tickers: pd.Series, days: pd.Series) -> np.ndarray:
    """The table's value for each ticker on its day."""
    rows, columns = table.index.get_indexer(days), table.columns.get_indexer(tickers)
    return table.to_numpy()[rows, columns]


def find_trades(strategy, bars: Bars, earnings: pd.DataFrame, rule, cfg: Config) -> pd.DataFrame:
    """The finished trades of a strategy's rule, before costs."""
    return simulate(strategy.find_setups(bars, earnings, rule, cfg), bars, strategy.exits(bars))
