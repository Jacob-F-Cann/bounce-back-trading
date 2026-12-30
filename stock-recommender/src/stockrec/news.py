"""Headline sentiment: display-only (news too recent to backtest); snapshots allow testing later."""

import logging
from functools import cache
from pathlib import Path

import feedparser
import numpy as np
import pandas as pd
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from stockrec.config import Config

COLUMNS = ["ticker", "published", "title", "publisher", "url"]
RSS = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={}&region=US&lang=en-US"
# Finance words the VADER lexicon lacks or misjudges, with their scores.
TERMS = {
    "beats": 2,
    "misses": -2,
    "upgrade": 2,
    "upgrades": 2,
    "upgraded": 2,
    "downgrade": -2,
    "downgrades": -2,
    "downgraded": -2,
    "bankruptcy": -3.5,
    "lawsuit": -2,
    "probe": -1.5,
    "recall": -2,
    "layoffs": -2,
    "buyback": 1.5,
    "surge": 2.5,
    "surges": 2.5,
    "plunge": -3,
    "plunges": -3,
    "soars": 2.5,
    "slumps": -2.5,
    "tumbles": -2.5,
    "sinks": -2,
    "rallies": 2,
    "jumps": 1.5,
    "outperform": 2,
    "underperform": -2,
}
# Words with an everyday sentiment that are neutral in market news.
NEUTRAL = {
    "share",
    "shares",
    "gross",
    "vice",
    "interest",
    "value",
    "outstanding",
    "security",
    "securities",
    "energy",
}
NEW_YORK = "America/New_York"
COLLECT_FROM = pd.Timedelta(hours=18)  # New York time at which each day's collection is due
log = logging.getLogger(__name__)


def _frame(rows: list[tuple]) -> pd.DataFrame:
    dtypes = dict.fromkeys(COLUMNS, "str") | {"published": "datetime64[ns, UTC]"}
    return pd.DataFrame(rows, columns=COLUMNS).astype(dtypes)


def _parse(ticker: str, item) -> tuple | None:
    """One row from a nested or flat yfinance item or an RSS entry; None if unusable."""
    try:
        content = item.get("content") or item
        title = " ".join((content.get("title") or "").split())
        epoch = content.get("providerPublishTime")
        iso = content.get("pubDate") or content.get("published")
        when = pd.to_datetime(epoch or iso or None, unit="s" if epoch else None, utc=True)
        provider = content.get("provider") or {}
        publisher = provider.get("displayName") or content.get("publisher")
        url = (content.get("canonicalUrl") or {}).get("url") or content.get("link")
        row = (ticker, when, title, publisher or "", url or "")
        return row if title and not pd.isna(when) else None
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None


def fetch_headlines(tickers: list[str], limit: int = 10) -> pd.DataFrame:
    """Up to `limit` headlines per ticker from yfinance, falling back to Yahoo RSS."""
    sources = (lambda t: yf.Ticker(t).news, lambda t: feedparser.parse(RSS.format(t)).entries)
    rows = []
    for ticker in tickers:
        found = {}
        for source in sources:
            try:
                for item in source(ticker) or []:
                    if row := _parse(ticker, item):
                        found.setdefault(row[2], row)
            except Exception as exc:  # third-party code; one ticker must not stop the rest
                log.warning("news fetch failed for %s: %s", ticker, exc)
            if found:
                break
        if not found:
            log.warning("no headlines for %s", ticker)
        rows += list(found.values())[:limit]
    return _frame(rows)


@cache
def _analyser() -> SentimentIntensityAnalyzer:
    analyser = SentimentIntensityAnalyzer()
    lexicon = analyser.lexicon | TERMS
    analyser.lexicon = {w: v for w, v in lexicon.items() if w not in NEUTRAL}
    return analyser


def score_headlines(headlines: pd.DataFrame) -> pd.DataFrame:
    """Copy of `headlines` with `score`, the VADER compound of each title."""
    scores = headlines["title"].map(lambda t: _analyser().polarity_scores(t)["compound"])
    return headlines.assign(score=scores.astype("float64"))


def summarise_sentiment(headlines: pd.DataFrame, asof: pd.Timestamp, cfg: Config) -> pd.DataFrame:
    """Mean title score per ticker over the lookback window ending at `asof` (naive means UTC)."""
    end = pd.Timestamp(asof)
    if end == end.normalize():
        end += pd.Timedelta(days=1) - pd.Timedelta(1, "ns")
    end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
    start = end - pd.Timedelta(days=cfg.news_lookback_days)
    recent = headlines[headlines["published"].between(start, end, inclusive="right")]
    tickers = pd.Index(headlines["ticker"].unique(), dtype="str", name="ticker")
    by_ticker = score_headlines(recent).groupby("ticker")["score"]
    stats = by_ticker.agg(["mean", "size"]).reindex(tickers)
    count = stats["size"].fillna(0).astype("int64")
    mean = stats["mean"].astype("float64").where(count >= cfg.min_headlines)
    cases = {"insufficient": mean.isna(), "positive": mean >= 0.15, "negative": mean <= -0.15}
    label = pd.Series(np.select([*cases.values()], [*cases], "neutral"), tickers, dtype="str")
    return pd.DataFrame({"sentiment": mean, "n_headlines": count, "sentiment_label": label})


def read_snapshot(path: str | Path) -> pd.DataFrame:
    """Every headline saved by save_snapshot."""
    saved = pd.read_csv(path, dtype=str, keep_default_na=False)
    for column in ("published", "fetched_at"):
        saved[column] = pd.to_datetime(saved[column], utc=True, format="ISO8601")
    return saved


def log_collection(path: str | Path, fetched: int, new: int) -> None:
    """Record one finished run over every ticker. Single stocks fetched in the app are not one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"collected_at": pd.Timestamp.now(tz="UTC"), "fetched": fetched, "new": new}
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def read_collections(path: str | Path) -> pd.DatetimeIndex:
    """When each collection finished, UTC. Empty if there is no file."""
    if not Path(path).exists():
        return pd.DatetimeIndex([], tz="UTC")
    return pd.DatetimeIndex(pd.to_datetime(pd.read_csv(path)["collected_at"], utc=True))


def _collection_day[Times: (pd.Timestamp, pd.DatetimeIndex)](times: Times) -> Times:
    """The day whose collection a time falls in: from 18:00 in New York to 18:00 the next day."""
    return (times.tz_convert(NEW_YORK).tz_localize(None) - COLLECT_FROM).normalize()


def missed_collections(collected: pd.DatetimeIndex, now: pd.Timestamp) -> list[pd.Timestamp]:
    """Days since the first collection that have none. The last one may still be made up."""
    if collected.empty:
        return []
    days = _collection_day(collected)
    return list(pd.date_range(days.min(), _collection_day(now)).difference(days))


def collection_due(collected: pd.DatetimeIndex, now: pd.Timestamp) -> bool:
    """True if nothing has been collected since the last 18:00 in New York."""
    return _collection_day(now) not in _collection_day(collected)


def save_snapshot(headlines: pd.DataFrame, path: str | Path = "data/headlines.csv") -> int:
    """Append unseen (ticker, title) rows with a UTC `fetched_at`; return how many."""
    path, key = Path(path), ["ticker", "title"]
    exists = path.exists() and path.stat().st_size > 0
    new = headlines[COLUMNS].drop_duplicates(key)
    if exists:
        old = pd.read_csv(path, usecols=key, dtype=str, keep_default_na=False)
        new = new[~pd.MultiIndex.from_frame(new[key]).isin(pd.MultiIndex.from_frame(old))]
    if len(new):
        path.parent.mkdir(parents=True, exist_ok=True)
        now = pd.Timestamp.now(tz="UTC")
        new.assign(fetched_at=now).to_csv(path, mode="a", header=not exists, index=False)
    return len(new)
