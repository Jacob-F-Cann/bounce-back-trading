"""Finds dips: an oversold stock near its support. See docs/STRATEGY_PLAN.md."""

from dataclasses import dataclass

import pandas as pd

from stockrec.config import Config
from stockrec.setups import list_setups, times_usual_volume, traded_enough, values_at
from stockrec.trades import Bars, Exits

FIRST_SCORED = 2006
RSI_DAYS = 14
TREND = 200  # days in the average a rising stock is above
SUPPORT_FROM, SUPPORT_TO = 6, 63  # support is the lowest price of these days before
BELOW_SUPPORT = 0.04  # the stop
TARGET = 20  # days in the average at which a trade is sold
LONGEST = 30  # trading days


@dataclass(frozen=True)
class DipRule:
    """What counts as a dip."""

    rsi: float
    rising: bool = False  # must close above the TREND average
    near: float | None = None  # must close at support or at most this far above it


STRICT = DipRule(rsi=35, rising=True, near=0.03)
BROAD = DipRule(rsi=40)


def wilder_rsi(close: pd.DataFrame) -> pd.DataFrame:
    """RSI with Wilder's smoothing. The project's rsi_14 uses a simple average instead."""
    change = close.diff()
    smooth = {"alpha": 1 / RSI_DAYS, "min_periods": RSI_DAYS}
    gain = change.clip(lower=0).ewm(**smooth).mean()
    loss = (-change).clip(lower=0).ewm(**smooth).mean()
    return 100 * gain / (gain + loss)


def _support(bars: Bars) -> pd.DataFrame:
    window = SUPPORT_TO - SUPPORT_FROM + 1
    return bars.low.shift(SUPPORT_FROM).rolling(window).min()


def find_setups(bars: Bars, earnings: pd.DataFrame, rule: DipRule, cfg: Config) -> pd.DataFrame:
    """Every day a stock is in a dip: ticker, signal and stop price. Ignores reports."""
    support = _support(bars)
    found = (wilder_rsi(bars.close) < rule.rsi) & traded_enough(bars, cfg) & support.notna()
    if rule.rising:
        found &= bars.close > bars.close.rolling(TREND).mean()
    if rule.near is not None:
        found &= (bars.close >= support) & (bars.close <= (1 + rule.near) * support)
    return list_setups(found, stop=support * (1 - BELOW_SUPPORT))


def exits(bars: Bars) -> Exits:
    return Exits(LONGEST, target=bars.close.rolling(TARGET).mean().shift(1))


def own_inputs(setups: pd.DataFrame, bars: Bars, earnings: pd.DataFrame) -> pd.DataFrame:
    """What is known at the signal about each setup's fall and where the price stands."""
    close = bars.close
    returns = close.pct_change(fill_method=None)
    usual = returns.rolling(63).std()
    crowd = (close / close.shift(5) - 1).mean(axis=1)
    tables = {
        "rsi": wilder_rsi(close),
        "fall": close / close.rolling(TARGET).max() - 1,
        "fall_speed": (close / close.shift(3) - 1) / usual,
        "worst_day": returns.rolling(5).min() / usual,
        "volume_now": times_usual_volume(bars),
        "to_support": close / _support(bars) - 1,
        "to_target": close.rolling(TARGET).mean() / close - 1,
        "to_trend": close / close.rolling(TREND).mean() - 1,
        "crowd_fall": pd.DataFrame({ticker: crowd for ticker in close}),
    }
    columns = {
        name: values_at(table, setups["ticker"], setups["signal"]) for name, table in tables.items()
    }
    return pd.DataFrame(columns, index=setups.index)
