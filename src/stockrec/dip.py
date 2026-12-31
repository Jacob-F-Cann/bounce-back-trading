"""Finds dips: an oversold stock near its support. See docs/STRATEGY_PLAN.md."""

from dataclasses import dataclass

import pandas as pd

from stockrec.config import Config
from stockrec.setups import known_bars, list_setups, traded_enough
from stockrec.trades import Bars, Exits, simulate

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


def find_setups(bars: Bars, rule: DipRule, cfg: Config) -> pd.DataFrame:
    """Every day a stock is in a dip: ticker, signal and stop price."""
    window = SUPPORT_TO - SUPPORT_FROM + 1
    support = bars.low.shift(SUPPORT_FROM).rolling(window).min()
    found = (wilder_rsi(bars.close) < rule.rsi) & traded_enough(bars, cfg) & support.notna()
    if rule.rising:
        found &= bars.close > bars.close.rolling(TREND).mean()
    if rule.near is not None:
        found &= (bars.close >= support) & (bars.close <= (1 + rule.near) * support)
    return list_setups(found, stop=support * (1 - BELOW_SUPPORT))


def find_trades(
    prices: pd.DataFrame, earnings: pd.DataFrame, rule: DipRule, cfg: Config
) -> pd.DataFrame:
    """The finished trades of a rule up to LAST_DAY, before costs. Reports are not used."""
    bars = known_bars(prices, cfg)
    exits = Exits(LONGEST, target=bars.close.rolling(TARGET).mean().shift(1))
    return simulate(find_setups(bars, rule, cfg), bars, exits)
