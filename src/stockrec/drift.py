"""Finds drift setups: a jump after an earnings report, then a pause. See docs/STRATEGY_PLAN.md."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockrec.config import Config
from stockrec.setups import busy, times_usual_volume, traded_enough, values_at
from stockrec.trades import Bars, Exits

FIRST_SCORED = 2008  # models need some years of reports first, and those begin in 2004
MAX_WAIT = 5  # trading days after the jump in which to buy
TRAIL = 50  # days in the average that ends a trade
LONGEST = 84  # trading days
COLUMNS = ["ticker", "jump", "signal", "stop"]


@dataclass(frozen=True)
class JumpRule:
    """What counts as a jump on the filing day or the next."""

    rise: float
    volume: float = 0.0  # times the usual volume
    gap: bool = False  # must open above the previous day's high


STRICT = JumpRule(rise=0.04, volume=1.5, gap=True)
BROAD = JumpRule(rise=0.02)
PAST_REPORTS = 4


def _report_days(earnings: pd.DataFrame, bars: Bars) -> np.ndarray:
    """True on each stock's filing days and the trading day after each."""
    calendar, tickers = bars.close.index, bars.close.columns
    filed = earnings[earnings["ticker"].isin(tickers) & (earnings["date"] >= calendar[0])]
    days = np.zeros(bars.close.shape, dtype=bool)
    rows = calendar.searchsorted(filed["date"])  # a filing on a closed day counts from the next
    columns = tickers.get_indexer(filed["ticker"])
    for later in (0, 1):
        inside = rows + later < len(calendar)
        days[rows[inside] + later, columns[inside]] = True
    return days


def _jumps(earnings: pd.DataFrame, bars: Bars, rule: JumpRule, cfg: Config) -> np.ndarray:
    """True where a stock jumped on a report, as known at that day's close."""
    rise = bars.close / bars.close.shift(1) - 1
    found = (rise >= rule.rise) & traded_enough(bars, cfg) & busy(bars, rule.volume)
    if rule.gap:
        found &= bars.open > bars.high.shift(1)
    return found.to_numpy() & _report_days(earnings, bars)


def _pause(high: np.ndarray, low: np.ndarray, close: np.ndarray, jump: int) -> int | None:
    """The first day after a jump that closes lower or stays inside the day before."""
    for day in range(jump + 1, min(jump + MAX_WAIT + 1, len(close))):
        if close[day] < low[jump]:
            return None  # the jump failed
        inside = high[day] <= high[day - 1] and low[day] >= low[day - 1]
        if close[day] < close[day - 1] or inside:
            return day
    return None


def find_setups(bars: Bars, earnings: pd.DataFrame, rule: JumpRule, cfg: Config) -> pd.DataFrame:
    """Every setup: its ticker, jump date, signal date and stop price (the jump day's low)."""
    high, low, close = (getattr(bars, name).to_numpy() for name in ("high", "low", "close"))
    calendar, tickers = bars.close.index, bars.close.columns
    rows = []
    for jump, column in zip(*np.nonzero(_jumps(earnings, bars, rule, cfg)), strict=True):
        signal = _pause(high[:, column], low[:, column], close[:, column], jump)
        if signal is not None:
            days = (calendar[jump], calendar[signal])
            rows.append((tickers[column], *days, low[jump, column]))
    setups = pd.DataFrame(rows, columns=COLUMNS)
    # Two jumps on one report can lead to the same signal; the first one is kept.
    return setups.drop_duplicates(["ticker", "signal"], ignore_index=True)


def exits(bars: Bars) -> Exits:
    return Exits(LONGEST, average=bars.close.rolling(TRAIL).mean())


def _earlier_reports(setups: pd.DataFrame, bars: Bars, earnings: pd.DataFrame) -> pd.Series:
    """The mean two-day move of the last PAST_REPORTS reports before the one of the setup."""
    calendar = bars.close.index
    # On the day after a filing: the move over that day and the filing day.
    moves = (bars.close / bars.close.shift(2) - 1).to_numpy()
    filed = {name: calendar.searchsorted(own["date"]) for name, own in earnings.groupby("ticker")}
    means = []
    for setup in setups.itertuples():
        days = filed[setup.ticker]
        days = days[days < calendar.get_loc(setup.jump) - 1][-PAST_REPORTS:]
        past = moves[days + 1, bars.close.columns.get_loc(setup.ticker)]
        known = past[np.isfinite(past)]
        means.append(known.mean() if len(known) else np.nan)
    return pd.Series(means, setups.index, dtype=float)


def own_inputs(setups: pd.DataFrame, bars: Bars, earnings: pd.DataFrame) -> pd.DataFrame:
    """What is known at the signal about each setup's jump and pause."""
    close, before = bars.close, bars.close.shift(1)
    usual_move = close.pct_change(fill_method=None).rolling(63).std().shift(1)

    def at_jump(table):
        return values_at(table, setups["ticker"], setups["jump"])

    now = values_at(close, setups["ticker"], setups["signal"])
    old, jumped = at_jump(before), at_jump(close)
    calendar = close.index
    waited = calendar.get_indexer(setups["signal"]) - calendar.get_indexer(setups["jump"])
    return pd.DataFrame(
        {
            "rise": jumped / old - 1,
            "rise_to_usual": (jumped / old - 1) / at_jump(usual_move),
            "gap": at_jump(bars.open) / old - 1,
            "jump_volume": at_jump(times_usual_volume(bars)),
            "kept": (now - old) / (jumped - old),
            "pullback": now / jumped - 1,
            "waited": waited,
            "to_stop": now / setups["stop"] - 1,
            "past_reports": _earlier_reports(setups, bars, earnings),
        },
        index=setups.index,
    )
