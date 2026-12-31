"""Simulates past trades from their setups, for docs/STRATEGY_PLAN.md. It places no orders."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from stockrec.features import get_calendar

STOPPED, TRAILED, TIME_UP = "stop", "average", "time"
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


def _sale(day_open: float, day_low: float, stop: float) -> float | None:
    """The price at which the stop sells today: the open if it is already below; None if not hit."""
    if day_open <= stop:
        return day_open
    return stop if day_low <= stop else None


def _follow(bars: dict, average: np.ndarray, start: int, signal: int, stop: float, longest: int):
    """The day, price and reason of a trade's sale. None while it is open on the last day.

    A close below the average sells at the next open, once a close from the signal on was
    above it. So does the last allowed day.
    """
    was_above = bool((bars["close"][signal:start] > average[signal:start]).any())
    leaving = None
    for day in range(start, len(average)):
        if np.isnan(bars["open"][day]):  # not traded today
            continue
        if leaving:
            return day, bars["open"][day], leaving
        price = _sale(bars["open"][day], bars["low"][day], stop)
        if price is not None:
            return day, price, STOPPED
        close = bars["close"][day]
        was_above = was_above or close > average[day]
        if was_above and close < average[day]:
            leaving = TRAILED
        elif day - start + 1 >= longest:
            leaving = TIME_UP
    return None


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

    A stop is hit at an unknown time, so the average stock is given that whole day.
    """
    if start == end:
        return float(group["session"][start])
    last = group["day" if reason == STOPPED else "overnight"][end]
    days = np.prod(1 + group["day"][start + 1 : end])
    return float((1 + group["session"][start]) * days * (1 + last) - 1)


def simulate(setups: pd.DataFrame, bars: Bars, average: pd.DataFrame, longest: int) -> pd.DataFrame:
    """One row per finished trade, before costs, in order of signal.

    `setups` has ticker, signal (a date) and stop (a price). A trade is bought at the open after
    its signal, unless that is at or below the stop or the stock's last trade is still open.
    Trades still open on the last day are left out.
    """
    calendar = bars.close.index
    group = _group_returns(bars)
    rows = []
    for ticker, own in setups.sort_values("signal").groupby("ticker"):
        prices = {name: getattr(bars, name)[ticker].to_numpy() for name in ("open", "low", "close")}
        line = average[ticker].to_numpy()
        free_from = 0
        for setup in own.itertuples():
            signal = calendar.get_loc(setup.signal)
            start = signal + 1
            if start < free_from or start >= len(calendar):
                continue
            paid = prices["open"][start]
            if not paid > setup.stop:  # also when there is no price
                continue
            sale = _follow(prices, line, start, signal, setup.stop, longest)
            if sale is None:
                break  # still open on the last day, so nothing later can be bought
            end, price, reason = sale
            free_from = end + 1
            dates = (setup.signal, calendar[start], calendar[end])
            others = _group_result(group, start, end, reason)
            rows.append((ticker, *dates, end - start + 1, reason, price / paid - 1, others))
    trades = pd.DataFrame(rows, columns=COLUMNS)
    return trades.sort_values(["signal", "ticker"], ignore_index=True)


def add_results(trades: pd.DataFrame, cost_bps: float) -> pd.DataFrame:
    """Adds `net`, the return after costs each way, and `result`, net minus the average stock."""
    cost = cost_bps / 10_000
    net = (1 + trades["gross"]) * (1 - cost) / (1 + cost) - 1
    return trades.assign(net=net, result=net - trades["group"])
