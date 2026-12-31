"""Finds breakouts: a new high out of a narrow base. See docs/STRATEGY_PLAN.md."""

from dataclasses import dataclass

import pandas as pd

from stockrec.config import Config
from stockrec.setups import (
    busy,
    list_setups,
    times_usual_volume,
    traded_enough,
    values_at,
)
from stockrec.trades import Bars, Exits

FIRST_SCORED = 2006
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


def _old_high(bars: Bars) -> pd.DataFrame:
    return bars.high.shift(1).rolling(HIGH).max()


def _base_depth(bars: Bars) -> pd.DataFrame:
    lowest, highest = bars.low.rolling(BASE).min(), bars.high.rolling(BASE).max()
    return (1 - lowest / highest).shift(1)


def find_setups(
    bars: Bars, earnings: pd.DataFrame, rule: BreakoutRule, cfg: Config
) -> pd.DataFrame:
    """Every day a stock closes above its old high: ticker, signal and loss. Ignores reports."""
    past = bars.close / bars.close.shift(STRENGTH) - 1
    found = (bars.close > _old_high(bars)) & (_base_depth(bars) <= rule.depth)
    found &= past.rank(axis=1, pct=True) >= 1 - rule.strongest
    found &= traded_enough(bars, cfg) & busy(bars, rule.volume)
    return list_setups(found, loss=LOSS)


def exits(bars: Bars) -> Exits:
    average = bars.close.ewm(span=TRAIL, min_periods=TRAIL, adjust=False).mean()
    return Exits(LONGEST, average=average, part=PART, part_gain=PART_GAIN)


def own_inputs(setups: pd.DataFrame, bars: Bars, earnings: pd.DataFrame) -> pd.DataFrame:
    """What is known at the signal about each setup's base and its breakout."""
    old_high, volume = _old_high(bars), bars.volume.shift(1)
    # How many days ago the old high was set.
    age = bars.high.shift(1).rolling(HIGH).apply(lambda days: HIGH - days.argmax(), raw=True)
    tables = {
        "base_depth": _base_depth(bars),
        "base_length": age,
        "base_volume": volume.rolling(BASE).mean() / volume.rolling(STRENGTH).mean(),
        "above_high": bars.close / old_high - 1,
        "place_in_day": (bars.close - bars.low) / (bars.high - bars.low),
        "volume_now": times_usual_volume(bars),
    }
    columns = {
        name: values_at(table, setups["ticker"], setups["signal"]) for name, table in tables.items()
    }
    return pd.DataFrame(columns, index=setups.index)
