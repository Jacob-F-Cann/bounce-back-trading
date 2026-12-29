"""Cached loading of prices, analysis and rankings for the demo and real sources."""

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import streamlit as st

from stockrec import data, earnings, recommend, synthetic, views
from stockrec.config import Config

ROOT = Path(__file__).parents[1]
DEMO = "Demo data"
REAL = "Real prices"
HISTORY_FROM = "2022-01-01"  # the earliest date the app shows
REFRESH_AGE_HOURS = 12

# As in the CLI: nothing was designed on fake data, so every demo date counts for the jump gate.
CONFIGS = {
    DEMO: replace(Config(), benchmark=synthetic.BENCHMARK, jump_from=Config.start, jump_to=None),
    REAL: Config(),
}


@dataclass(frozen=True)
class Dataset:
    """Everything loaded for one source, before the viewer's watchlist is applied."""

    source: str  # DEMO or REAL
    tickers: tuple[str, ...]  # names requested from the loaders; empty for the demo
    prices: pd.DataFrame  # daily OHLCV indexed by (date, ticker)
    analysis: recommend.Analysis  # fitted models, features and the last price date
    close: pd.DataFrame  # close as dates x tickers, including the benchmark
    earnings: pd.DataFrame | None  # filing dates; None if the file was rejected
    earnings_problem: str | None  # why the earnings file was ignored
    stocks: list[str]  # loaded stock tickers, sorted
    default_watchlist: list[str]  # the watchlist a new session starts with

    @property
    def synthetic(self) -> bool:
        return self.source == DEMO

    @property
    def cfg(self) -> Config:
        return CONFIGS[self.source]

    @property
    def benchmark(self) -> str:
        return self.cfg.benchmark


@st.cache_data(ttl=3600, show_spinner="Loading prices...")
def load(source, tickers, _max_age=float("inf")):  # inf: use cached files, fetch missing ones
    if source == DEMO:
        return synthetic.make_prices("jump")
    prices = data.load_prices(list(tickers), Config(), max_age_hours=_max_age)
    return prices[prices.index.get_level_values("date") >= max(Config().start, HISTORY_FROM)]


@st.cache_data(ttl=3600, show_spinner="Testing the models and ranking...")
def analyse(source, tickers):
    """(analysis, filing dates, problem with the earnings file)."""
    prices = load(source, tickers)
    filed, problem = None, None
    try:
        if source == DEMO:
            filed = synthetic.make_earnings(prices)
        else:
            filed = earnings.read_earnings(ROOT / "data" / "earnings.csv")
    except ValueError as exc:
        problem = f"Earnings file ignored: {exc}"
    kind = "synthetic" if source == DEMO else "yfinance"
    analysis = recommend.analyse(prices, CONFIGS[source], kind, earnings=filed)
    return analysis, filed, problem


@st.cache_data(ttl=3600)
def closes(source, tickers):
    close = views.close_table(load(source, tickers), CONFIGS[source].benchmark)
    return close[close.index >= HISTORY_FROM]


@st.cache_data(ttl=3600, show_spinner=False)
def ranked(source, tickers, watchlist, headlines):
    """Today's recommendations. A new watchlist re-ranks without refitting any model."""
    prices = load(source, tickers)
    analysis = analyse(source, tickers)[0]
    return recommend.recommend(analysis, prices, list(watchlist), CONFIGS[source], headlines)


def refresh_prices(source: str, tickers: tuple[str, ...]) -> None:
    """Drop the cached results for these names and fetch prices that have gone stale."""
    for cached in (load, analyse, closes):
        cached.clear(source, tickers)
    ranked.clear()
    load(source, tickers, _max_age=REFRESH_AGE_HOURS)


def read_ticker_lists(source: str) -> tuple[list[str], tuple[str, ...]]:
    """(saved watchlist, names to load). Both are empty for the demo."""
    if source == DEMO:
        return [], ()
    saved = ROOT / "watchlist.txt"
    watchlist = data.read_tickers(saved) if saved.exists() else []
    universe = data.read_tickers(ROOT / "universe.txt")
    return watchlist, tuple(dict.fromkeys(universe + watchlist))


def read_dataset(source: str, tickers: tuple[str, ...], watchlist: list[str]) -> Dataset:
    prices = load(source, tickers)
    analysis, filed, problem = analyse(source, tickers)
    close = closes(source, tickers)
    stocks = sorted(analysis.features.index)
    if source == DEMO:
        watchlist = stocks[:3]
    return Dataset(
        source=source,
        tickers=tickers,
        prices=prices,
        analysis=analysis,
        close=close,
        earnings=filed,
        earnings_problem=problem,
        stocks=stocks,
        default_watchlist=watchlist,
    )


def read_ai_group(source: str, stocks: list[str]) -> list[str]:
    """The names compared as the "AI group"; an example group for the demo."""
    if source == DEMO:
        return stocks[:12]
    listed = ROOT / "ai_group.txt"
    return data.read_tickers(listed) if listed.exists() else []
