"""Finds breakouts: a new high out of a narrow base. See docs/STRATEGY_PLAN.md."""

from dataclasses import dataclass

import pandas as pd

from stockrec.config import Config
from stockrec.setups import busy, known_bars, list_setups, traded_enough
from stockrec.trades import Bars, Exits, simulate

HIGH, BASE, STRENGTH = 63, 25, 126  # days of the old high, the base and the past return
LOSS = 0.075  # the stop, below the price paid
PART, PART_GAIN = 1 / 3, 0.175  # a third is sold at this gain
TRAIL = 21  # days in the moving average (EMA) that ends the rest
LONGEST = 63  # trading days


@dataclass(frozen=True)
class BreakoutRule:
    """What counts as a breakout."""

    depth: float  # the base's largest fall from high to low
    volume: float = 0.0  # times the usual volume
    strongest: float = 1.0  # share of the stocks, by past return, that qualify


STRICT = BreakoutRule(depth=0.15, volume=1.5, strongest=1 / 3)
BROAD = BreakoutRule(depth=0.25)


def find_setups(bars: Bars, rule: BreakoutRule, cfg: Config) -> pd.DataFrame:
    """Every day a stock closes above its old high: ticker, signal and loss."""
    before_high, before_low = bars.high.shift(1), bars.low.shift(1)
    depth = 1 - before_low.rolling(BASE).min() / before_high.rolling(BASE).max()
    past = bars.close / bars.close.shift(STRENGTH) - 1
    found = (bars.close > before_high.rolling(HIGH).max()) & (depth <= rule.depth)
    found &= past.rank(axis=1, pct=True) >= 1 - rule.strongest
    found &= traded_enough(bars, cfg) & busy(bars, rule.volume)
    return list_setups(found, loss=LOSS)


def find_trades(
    prices: pd.DataFrame, earnings: pd.DataFrame, rule: BreakoutRule, cfg: Config
) -> pd.DataFrame:
    """The finished trades of a rule up to LAST_DAY, before costs. Reports are not used."""
    bars = known_bars(prices, cfg)
    average = bars.close.ewm(span=TRAIL, min_periods=TRAIL, adjust=False).mean()
    exits = Exits(LONGEST, average=average, part=PART, part_gain=PART_GAIN)
    return simulate(find_setups(bars, rule, cfg), bars, exits)
