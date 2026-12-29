"""Earnings dates from SEC 8-K filings, and the features and estimates built on them."""

import json
import logging
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from stockrec.config import Config
from stockrec.features import get_calendar, wide_close

log = logging.getLogger(__name__)

YEAR = 252  # trading days
FIRST_FILING = "2004-08-23"  # 8-K item 2.02 did not exist before this date


def _table(rows) -> pd.DataFrame:
    out = pd.DataFrame(rows, columns=["ticker", "date"]).astype({"ticker": "str"})
    out["date"] = pd.to_datetime(out["date"]).dt.as_unit("ns")
    return out.drop_duplicates().sort_values(["ticker", "date"], ignore_index=True)


def read_earnings(path: str | Path = "data/earnings.csv") -> pd.DataFrame:
    """Filing dates (ticker, date); empty if there is no file."""
    if not Path(path).exists():
        return _table([])
    try:
        raw = pd.read_csv(path, dtype=str)
        dates = pd.to_datetime(raw["date"], format="%Y-%m-%d")
        if raw["ticker"].isna().any() or dates.isna().any():
            raise ValueError("empty ticker or date")
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path}: need columns ticker,date (YYYY-MM-DD): {exc}") from exc
    return _table(raw.assign(ticker=raw["ticker"].str.strip().str.upper(), date=dates))


def _get_json(name: str) -> dict:
    """One JSON document from data.sec.gov, at most 8 requests a second, 4 attempts."""
    agent = os.environ.get("SEC_USER_AGENT", "stock-recommender/0.1")
    url = f"https://data.sec.gov/submissions/{name}"
    for attempt in range(4):
        time.sleep(0.125 + 2 * attempt)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": agent})
            with urllib.request.urlopen(request, timeout=30) as reply:
                return json.load(reply)
        except Exception:  # network, HTTP status, cut-off or bad JSON
            if attempt == 3:
                raise


def _filing_dates(cik: int, start: str) -> list[str]:
    """Dates from `start` on of one company's 8-K filings with item 2.02 (results)."""
    filings = _get_json(f"CIK{cik:010d}.json")["filings"]
    older = [f["name"] for f in filings.get("files", []) if f["filingTo"] >= start]
    dates = []
    for page in [filings["recent"], *map(_get_json, older)]:
        rows = zip(page["form"], page["items"], page["filingDate"], strict=True)
        dates += [day for form, items, day in rows if form == "8-K" and "2.02" in items]
    return [day for day in dates if day >= start]


def update_earnings(
    tickers: list[str], ciks_path: str | Path = "ciks.csv", path: str | Path = "data/earnings.csv"
) -> pd.DataFrame:
    """Save the dates of 8-K item 2.02 filings. A ticker that fails keeps its old rows."""
    ciks = dict(pd.read_csv(ciks_path)[["ticker", "cik"]].itertuples(index=False))
    old = read_earnings(path)
    start = max(Config().start, FIRST_FILING)
    fresh = {}
    for ticker in dict.fromkeys(tickers):
        try:
            fresh[ticker] = _filing_dates(ciks[ticker], start)
        except Exception as exc:  # one bad ticker (or no CIK) must not lose the others
            log.warning("%s: no new earnings dates: %r", ticker, exc)
    new = _table([(ticker, day) for ticker, days in fresh.items() for day in days])
    out = _table(pd.concat([old[~old["ticker"].isin(list(fresh))], new]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, date_format="%Y-%m-%d")
    return out


def _positions(dates: pd.Series, calendar: pd.DatetimeIndex) -> np.ndarray:
    """First calendar position on or after each filing; filings outside the calendar are dropped."""
    inside = dates[(dates >= calendar[0]) & (dates <= calendar[-1])]
    return np.unique(calendar.searchsorted(inside))


def _stock_features(price: np.ndarray, filings: np.ndarray, horizon: int) -> dict:
    """`due5`, `esize` and `since` for one stock, from the calendar positions of its filings."""
    n = len(price)
    # A report may come after the close, so the reaction is known at filing + 1.
    observed = filings[(filings > 0) & (filings + 1 < n)]
    known_at = observed + 1
    moves = pd.Series(price[known_at] / price[observed - 1] - 1, index=known_at).abs()
    esize = moves.rolling(4, min_periods=2).mean().reindex(range(n)).ffill()
    last = pd.Series(known_at, index=known_at, dtype="float64").reindex(range(n)).ffill()
    due = np.zeros(n)  # 1 if a year after some filing is 1 to horizon + 3 days ahead
    for anniversary in filings + YEAR:
        due[max(anniversary - horizon - 3, 0) : max(min(anniversary, n), 0)] = 1
    return {"due5": due, "esize": esize.to_numpy(), "since": np.arange(n) - last.to_numpy()}


def earnings_features(
    prices: pd.DataFrame, earnings: pd.DataFrame, benchmark: str, horizon: int
) -> pd.DataFrame:
    """`due5`, `esize` and `since` for every date and stock; NaN for stocks without filings."""
    calendar = get_calendar(prices, benchmark)
    close = wide_close(prices, calendar).drop(columns=benchmark)
    out = {name: np.full(close.shape, np.nan) for name in ("due5", "esize", "since")}
    filed = dict(tuple(earnings.groupby("ticker")["date"]))
    for column, ticker in enumerate(close.columns):
        if ticker not in filed:
            continue
        filings = _positions(filed[ticker], calendar)
        if not len(filings):
            continue
        values = _stock_features(close[ticker].to_numpy(), filings, horizon)
        for name, series in values.items():
            out[name][:, column] = series
    index = pd.MultiIndex.from_product([calendar, close.columns], names=["date", "ticker"])
    return pd.DataFrame({name: table.ravel() for name, table in out.items()}, index=index)


def upcoming(earnings: pd.DataFrame, calendar: pd.DatetimeIndex, days: int = 14) -> pd.DataFrame:
    """Filings expected within `days` calendar days: last year's date plus 252 trading days."""
    start = calendar[-1] + pd.Timedelta(days=1)
    future = pd.bdate_range(start, calendar[-1] + pd.Timedelta(days=days))
    rows = []
    for ticker, dates in earnings.groupby("ticker")["date"]:
        ahead = _positions(dates, calendar) + YEAR - len(calendar)
        rows += [(ticker, future[i]) for i in ahead if 0 <= i < len(future)]
    out = _table(rows).sort_values(["date", "ticker"], ignore_index=True)
    return out.assign(estimated=True)
