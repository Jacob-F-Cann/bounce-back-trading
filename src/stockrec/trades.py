"""Simulates past trades from their setups, for docs/STRATEGY_PLAN.md. It places no orders."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from stockrec.features import get_calendar

STOPPED, TARGET, TRAILED, TIME_UP = "stop", "target", "average", "time"
WITHIN_DAY = (STOPPED, TARGET)  # sales at an unknown time of the day
COLUMNS = ["ticker", "signal", "bought", "sold", "days", "reason", "gross", "group"]


class Bars(NamedTuple):
    """Daily prices of the stocks, each as dates x tickers on the benchmark's calendar."""

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame


def make_bars(prices: pd.DataFrame, benchmark: str) -> Bars:
    """Wide tables of a (date, ticker) panel, without the benchmark. Gaps stay NaN."""
    calendar = get_calendar(prices, benchmark)
    stocks = prices.drop(index=benchmark, level="ticker")
    return Bars(*(stocks[name].unstack("ticker").reindex(calendar) for name in Bars._fields))


class Exits(NamedTuple):
    """How a strategy's trades end, apart from the stop. Tables are dates x tickers."""

    longest: int  # trading days
    average: pd.DataFrame | None = None  # sells at the open after a close below it
    target: pd.DataFrame | None = None  # sells at this price, known since the day before
    part: float = 0.0  # share sold at `part_gain`; the average then rules the rest only
    part_gain: float = 0.0


class Sale(NamedTuple):
    day: int
    price: float
    reason: str
    share: float


class _Path(NamedTuple):
    """One stock's prices and exit lines, as arrays."""

    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    average: np.ndarray
    target: np.ndarray


def _path(bars: Bars, exits: Exits, ticker: str) -> _Path:
    never = np.full(len(bars.close), np.nan)  # comparisons with NaN are false
    lines = [
        never if table is None else table[ticker].to_numpy()
        for table in (exits.average, exits.target)
    ]
    prices = [getattr(bars, name)[ticker].to_numpy() for name in _Path._fields[:4]]
    return _Path(*prices, *lines)


def _sale_within_day(path: _Path, day: int, stop: float, goal: float) -> tuple | None:
    """The price and reason of a sale at the stop or the goal, if one is hit.

    An open beyond either sells at the open. If both are touched later, the stop counts.
    """
    if path.open[day] <= stop:
        return path.open[day], STOPPED
    if path.open[day] >= goal:
        return path.open[day], TARGET
    if path.low[day] <= stop:
        return stop, STOPPED
    return (goal, TARGET) if path.high[day] >= goal else None


def _follow(path: _Path, exits: Exits, signal: int, stop: float) -> list[Sale]:
    """The sales of one trade, bought the day after `signal`. Empty if it never ended.

    A close below the average sells at the next open, once a close from the signal on was
    above it. So does the last allowed day.
    """
    start = signal + 1
    part_goal = path.open[start] * (1 + exits.part_gain)
    was_above = path.close[signal] > path.average[signal]
    sales, held, leaving = [], 1.0, None
    for day in range(start, len(path.close)):
        if np.isnan(path.open[day]):  # not traded today
            continue
        if leaving:
            return [*sales, Sale(day, path.open[day], leaving, held)]
        waiting = exits.part > 0 and not sales
        found = _sale_within_day(path, day, stop, part_goal if waiting else path.target[day])
        if found and waiting and found[1] == TARGET:
            sales.append(Sale(day, *found, exits.part))
            held -= exits.part
            waiting = False
            # The rest can still be stopped today, but only if the goal came first for certain.
            opened_there = path.open[day] >= part_goal
            found = (stop, STOPPED) if opened_there and path.low[day] <= stop else None
        if found:
            return [*sales, Sale(day, *found, held)]
        was_above = was_above or path.close[day] > path.average[day]
        if was_above and not waiting and path.close[day] < path.average[day]:
            leaving = TRAILED
        elif day - start + 1 >= exits.longest:
            leaving = TIME_UP
    return []


def _group_returns(bars: Bars) -> dict[str, np.ndarray]:
    """The average stock's return each day: overnight, from open to close, and both."""
    before = bars.close.shift(1)
    parts = {
        "overnight": bars.open / before - 1,
        "session": bars.close / bars.open - 1,
        "day": bars.close / before - 1,
    }
    return {name: table.mean(axis=1).to_numpy() for name, table in parts.items()}


def _group_result(group: dict[str, np.ndarray], start: int, end: int, reason: str) -> float:
    """What the average stock returned from the open of `start` to the sale on `end`.

    A stop or target is hit at an unknown time, so the average stock is given that whole day.
    """
    if start == end:
        return float(group["session"][start])
    last = group["day" if reason in WITHIN_DAY else "overnight"][end]
    days = np.prod(1 + group["day"][start + 1 : end])
    return float((1 + group["session"][start]) * days * (1 + last) - 1)


def _stop_price(setup, paid: float) -> float:
    """A setup gives its stop as a price, or as `loss`: a share of the price paid."""
    return setup.stop if hasattr(setup, "stop") else paid * (1 - setup.loss)


def simulate(setups: pd.DataFrame, bars: Bars, exits: Exits) -> pd.DataFrame:
    """One row per finished trade, before costs, in order of signal.

    `setups` has ticker, signal (a date), and stop (a price) or loss (a share of the price
    paid). A trade is bought at the open after its signal, unless that is at or below the stop,
    at or above the target, or the stock's last trade is still open. Trades still open on the
    last day are left out. `sold` and `reason` are those of the last sale.
    """
    calendar = bars.close.index
    group = _group_returns(bars)
    rows = []
    for ticker, own in setups.sort_values("signal").groupby("ticker"):
        path = _path(bars, exits, ticker)
        free_from = 0
        for setup in own.itertuples():
            signal = calendar.get_loc(setup.signal)
            start = signal + 1
            if start < free_from or start >= len(calendar):
                continue
            paid = path.open[start]
            stop = _stop_price(setup, paid)
            if not paid > stop or paid >= path.target[start]:  # also when there is no price
                continue
            sales = _follow(path, exits, signal, stop)
            if not sales:
                break  # still open on the last day, so nothing later can be bought
            last = sales[-1]
            free_from = last.day + 1
            gross = sum(sale.share * (sale.price / paid - 1) for sale in sales)
            others = sum(
                sale.share * _group_result(group, start, sale.day, sale.reason) for sale in sales
            )
            dates = (setup.signal, calendar[start], calendar[last.day])
            rows.append((ticker, *dates, last.day - start + 1, last.reason, gross, others))
    trades = pd.DataFrame(rows, columns=COLUMNS)
    return trades.sort_values(["signal", "ticker"], ignore_index=True)


def add_results(trades: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    """Adds `net`, the return after costs each way, and `result`, net minus the average stock."""
    cost = cost_bps / 10_000
    net = (1 + trades["gross"]) * (1 - cost) / (1 + cost) - 1
    return trades.assign(net=net, result=net - trades["group"])
