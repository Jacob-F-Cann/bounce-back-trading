"""Cached loading of prices, analysis and rankings for the demo and real sources."""

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import streamlit as st

from stockrec import (
    data,
    demo,
    earnings,
    exposure,
    past_scores,
    recommend,
    saved_analysis,
    sec,
    sec_accounts,
    synthetic,
    views,
)
from stockrec.config import Config
from stockrec.explain import Explanation, explain
from stockrec.sec_accounts import CheckedAccounts

ROOT = Path(__file__).parents[1]
DEMO = "Simulated prices"  # real tickers, invented prices; nothing is downloaded
REAL = "Real prices"  # downloaded; only for the app on the viewer's own computer
HISTORY_FROM = Config.start  # the earliest date the app shows
REFRESH_AGE_HOURS = 12
KEEP_FOR = "12h"  # testing the models on real prices is slow
# Full paths, because a host may start the app from the repository root.
PRICE_CACHE = ROOT / "data" / "cache"
EARNINGS_FILE = ROOT / "earnings.csv"  # in git, because fetching it takes minutes
ANALYSIS_FILE = ROOT / "data" / "analysis.pickle"  # so that a restart need not repeat it
HEADLINES_FILE = ROOT / "data" / "headlines.csv"
COLLECTIONS_FILE = ROOT / "data" / "collections.csv"  # when headlines were collected
CIKS_FILE = ROOT / "ciks.csv"
PAST_SCORES = ROOT / past_scores.FOLDER  # in git, so that a new host need not refit the tests
EARNINGS_AGE_DAYS = 30  # offer an update when the newest filing is older than this

CONFIGS = {DEMO: demo.CONFIG, REAL: Config()}


def on_own_computer() -> bool:
    """True if the app is opened at a local address.

    Only then does it download prices and save the database. A public host would pass on Yahoo's
    data, record its visitors' choices, and lose the files when it restarts.
    """
    return urlsplit(st.context.url or "").hostname in ("localhost", "127.0.0.1")


def sources() -> list[str]:
    """What this viewer can choose from, the default first."""
    return [REAL, DEMO] if on_own_computer() else [DEMO]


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
    scores_saved_on: str | None  # date of the saved past scores; None if all were calculated now
    stocks: list[str]  # loaded stock tickers, sorted
    default_watchlist: list[str]  # the watchlist a new session starts with
    # Saved watchlist names and yardsticks outside the universe: shown, but never part of a
    # model or ranking.
    extra_prices: pd.DataFrame  # like `prices`
    extra_close: pd.DataFrame  # like `close`, on the benchmark's dates

    @property
    def synthetic(self) -> bool:
        return self.source == DEMO

    @property
    def cfg(self) -> Config:
        return CONFIGS[self.source]

    @property
    def benchmark(self) -> str:
        return self.cfg.benchmark

    @property
    def yardsticks(self) -> dict[str, str]:
        """Ticker by yardstick name, for exposure.sensitivities."""
        return exposure.YARDSTICKS

    @property
    def all_close(self) -> pd.DataFrame:
        """Closes of every loaded name."""
        return self.close.join(self.extra_close)

    def bars(self, ticker: str) -> pd.DataFrame:
        """One name's daily prices, by date."""
        prices = self.extra_prices if ticker in self.extra_close else self.prices
        return prices.xs(ticker, level="ticker").sort_index()

    def closest(self, ticker: str, n: int) -> pd.Series:
        """The `n` universe stocks that have moved most like any loaded name."""
        close = self.close
        if ticker in self.extra_close:
            close = close.join(self.extra_close[ticker])
        return views.closest(close, ticker, self.benchmark, n=n)


@st.cache_data(ttl=KEEP_FOR, show_spinner="Loading prices...")
def load(source, tickers, _max_age=float("inf")):  # inf: use cached files, fetch missing ones
    if source == DEMO:
        return demo.make_prices()
    return data.load_prices(list(tickers), Config(), PRICE_CACHE, max_age_hours=_max_age)


@st.cache_data(ttl=KEEP_FOR, show_spinner="Loading your watchlist...")
def load_extra(names, _max_age=float("inf")):
    """Prices of names outside the universe, without the benchmark."""
    cfg = Config()
    prices = data.load_prices(list(names), cfg, PRICE_CACHE, max_age_hours=_max_age)
    return prices[prices.index.get_level_values("ticker").isin(names)]


@st.cache_data(
    ttl=KEEP_FOR, show_spinner="Scoring the stocks. Real prices can take a few minutes..."
)
def analyse(source, tickers):
    """(analysis, filing dates, problem with the earnings file, date of the saved scores)."""
    prices = load(source, tickers)
    filed, problem = None, None
    try:
        if source == DEMO:
            filed = demo.make_earnings()
        else:
            filed = earnings.read_earnings(EARNINGS_FILE)
    except ValueError as exc:
        problem = f"Earnings file ignored: {exc}"
    kind = "synthetic" if source == DEMO else "yfinance"
    past = None if source == DEMO else past_scores.load(PAST_SCORES, tickers)
    cfg = CONFIGS[source]
    key = None if source == DEMO else saved_analysis.key_for(prices, filed, past, cfg)
    analysis = saved_analysis.load(ANALYSIS_FILE, key) if key else None
    if analysis is None:
        analysis = recommend.analyse(prices, cfg, kind, earnings=filed, past=past)
        if key:
            saved_analysis.save(ANALYSIS_FILE, key, analysis)
    return analysis, filed, problem, past.saved_on if past else None


@st.cache_data(ttl=KEEP_FOR, max_entries=6, show_spinner="Explaining the model...")
def explanation(source: str, tickers: tuple[str, ...], model: str) -> Explanation:
    """SHAP values for one key of Analysis.explainable, worked out when a page first asks."""
    return explain(analyse(source, tickers)[0].explainable[model])


@st.cache_data(ttl=KEEP_FOR)
def closes(source, tickers):
    return views.close_table(load(source, tickers), CONFIGS[source].benchmark)


@st.cache_data(ttl=KEEP_FOR, show_spinner=False)
def ranked(source, tickers, watchlist, headlines):
    """Today's recommendations. A new watchlist re-ranks without refitting any model."""
    prices = load(source, tickers)
    analysis = analyse(source, tickers)[0]
    return recommend.recommend(analysis, prices, list(watchlist), CONFIGS[source], headlines)


@st.cache_data(ttl=KEEP_FOR, max_entries=100, show_spinner="Loading the company's accounts...")
def load_accounts(source: str, ticker: str) -> CheckedAccounts:
    """One company's accounts from Yahoo and the SEC; the demo has a single invented company."""
    if source == DEMO:
        return CheckedAccounts(synthetic.make_accounts(), None, pd.DataFrame())
    return sec_accounts.fetch_checked_accounts(ticker, sec.read_ciks(CIKS_FILE).get(ticker))


def refresh_prices(source: str, tickers: tuple[str, ...], watchlist: list[str]) -> None:
    """Drop the cached results for these names and fetch prices that have gone stale."""
    for cached in (load, analyse, closes):
        cached.clear(source, tickers)
    explanation.clear()
    ranked.clear()
    load(source, tickers, _max_age=REFRESH_AGE_HOURS)
    load_extra.clear()
    load_extra(_outside_universe(watchlist, tickers), _max_age=REFRESH_AGE_HOURS)


def _outside_universe(watchlist: list[str], tickers: tuple[str, ...]) -> tuple[str, ...]:
    """Watchlist names and yardsticks to load separately from the universe and benchmark."""
    wanted = dict.fromkeys([*watchlist, *exposure.YARDSTICKS.values()])
    return tuple(name for name in wanted if name not in {*tickers, Config().benchmark})


@st.cache_data(ttl=KEEP_FOR, show_spinner=False)
def newest_filing() -> pd.Timestamp:
    """The last filing date in the file; NaT if there is none or the file cannot be read."""
    try:
        return earnings.read_earnings(EARNINGS_FILE)["date"].max()
    except ValueError:  # analyse reports what is wrong with the file
        return pd.NaT


def earnings_need_update() -> bool:
    """True without filing dates, or if the newest is over a month old.

    The file's own time says nothing: on a host it is the time of the last restart.
    """
    newest = newest_filing()
    return pd.isna(newest) or (pd.Timestamp.now() - newest).days > EARNINGS_AGE_DAYS


def update_earnings(source: str, tickers: tuple[str, ...]) -> None:
    """Download filing dates from the SEC and drop the results that used the old ones."""
    earnings.update_earnings(list(tickers), CIKS_FILE, EARNINGS_FILE)
    newest_filing.clear()
    analyse.clear(source, tickers)
    explanation.clear()
    ranked.clear()


def read_ticker_lists(source: str) -> tuple[list[str], tuple[str, ...]]:
    """(saved watchlist, universe that the models use). Both are empty for the demo."""
    if source == DEMO:
        return [], ()
    saved = ROOT / "watchlist.txt"
    watchlist = data.read_tickers(saved) if saved.exists() else []
    universe = data.read_tickers(ROOT / "universe.txt")
    return watchlist, tuple(universe)


def read_dataset(source: str, tickers: tuple[str, ...], watchlist: list[str]) -> Dataset:
    prices = load(source, tickers)
    analysis, filed, problem, scores_saved_on = analyse(source, tickers)
    close = closes(source, tickers)
    stocks = sorted(analysis.features.index)
    if source == DEMO:
        watchlist = [*demo.STARTING_WATCHLIST, *demo.LINKED]
        extra = demo.make_extra_prices(prices)
    else:
        extra = load_extra(_outside_universe(watchlist, tickers))
    return Dataset(
        source=source,
        tickers=tickers,
        prices=prices,
        analysis=analysis,
        close=close,
        earnings=filed,
        earnings_problem=problem,
        scores_saved_on=scores_saved_on,
        stocks=stocks,
        default_watchlist=watchlist,
        extra_prices=extra,
        extra_close=views.close_on(extra, close.index),
    )


def read_ai_group(stocks: list[str]) -> list[str]:
    """The loaded names compared as the "AI group"."""
    listed = ROOT / "ai_group.txt"
    group = data.read_tickers(listed) if listed.exists() else []
    return [ticker for ticker in group if ticker in stocks]
