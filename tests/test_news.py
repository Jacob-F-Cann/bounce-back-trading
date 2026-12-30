import logging
import time
from types import SimpleNamespace

import pandas as pd
import pytest

from stockrec import news
from stockrec.config import Config

NESTED = {
    "content": {
        "title": "Nested title",
        "pubDate": "2024-03-01T12:00:00Z",
        "provider": {"displayName": "Wire"},
        "canonicalUrl": {"url": "https://example.com/n"},
    }
}
FLAT = {
    "title": "Flat title",
    "providerPublishTime": 1709294400,  # 2024-03-01 12:00 UTC
    "publisher": "Desk",
    "link": "https://example.com/f",
}
NOON = pd.Timestamp("2024-03-01 12:00", tz="UTC")


def fake_sources(monkeypatch, yahoo: dict, rss: dict | None = None):
    """Replace yfinance and feedparser; an exception value in `yahoo` is raised."""

    class Ticker:
        def __init__(self, ticker):
            self.ticker = ticker

        @property
        def news(self):
            value = yahoo.get(self.ticker)
            if isinstance(value, Exception):
                raise value
            return value

    def parse(url):
        ticker = url.split("?s=")[1].split("&")[0]
        return SimpleNamespace(entries=(rss or {}).get(ticker, []))

    monkeypatch.setattr(news.yf, "Ticker", Ticker)
    monkeypatch.setattr(news.feedparser, "parse", parse)


def headlines(rows):
    """Headline frame from (ticker, published, title) tuples."""
    return news._frame([(t, pd.Timestamp(p, tz="UTC"), title, "", "") for t, p, title in rows])


def score(title):
    return news.score_headlines(headlines([("A", "2024-03-01", title)]))["score"].iloc[0]


def assert_contract_dtypes(frame):
    assert list(frame.columns) == news.COLUMNS
    assert str(frame["published"].dtype) == "datetime64[ns, UTC]"
    for column in ["ticker", "title", "publisher", "url"]:
        assert frame[column].dtype == "str"


def test_fetch_nested_and_flat(monkeypatch):
    fake_sources(monkeypatch, {"AAA": [NESTED, FLAT, FLAT]})
    out = news.fetch_headlines(["AAA"])
    assert_contract_dtypes(out)
    assert out.values.tolist() == [
        ["AAA", NOON, "Nested title", "Wire", "https://example.com/n"],
        ["AAA", NOON, "Flat title", "Desk", "https://example.com/f"],
    ]
    assert len(news.fetch_headlines(["AAA"], limit=1)) == 1


def test_fetch_skips_malformed_items(monkeypatch):
    bad = [
        None,
        "text",
        {},
        {"content": None},
        {"title": None, "providerPublishTime": 1709294400},
        {"title": "No date"},
        {"title": "Bad date", "providerPublishTime": "soon"},
        {"content": {"title": "Bad date", "pubDate": "not a date"}},
    ]
    sparse = {
        "content": {
            "title": "Sparse",
            "pubDate": "2024-03-01T12:00:00Z",
            "provider": None,
            "canonicalUrl": None,
        }
    }
    fake_sources(monkeypatch, {"AAA": [*bad, sparse]})
    out = news.fetch_headlines(["AAA"])
    assert out[["title", "publisher", "url"]].values.tolist() == [["Sparse", "", ""]]


def test_one_ticker_failing_does_not_stop_the_rest(monkeypatch, caplog):
    fake_sources(monkeypatch, {"BAD": RuntimeError("boom"), "OK": [FLAT]})
    with caplog.at_level(logging.WARNING):
        out = news.fetch_headlines(["BAD", "OK"])
    assert out["ticker"].tolist() == ["OK"]
    assert "boom" in caplog.text


@pytest.mark.parametrize("primary", [RuntimeError("boom"), [], None, [{"title": "No date"}]])
def test_rss_fallback(monkeypatch, primary):
    entry = {
        "title": "From RSS",
        "published": "Fri, 01 Mar 2024 12:00:00 +0000",
        "published_parsed": time.gmtime(1709294400),
        "link": "https://example.com/r",
    }
    fake_sources(monkeypatch, {"AAA": primary}, {"AAA": [entry]})
    out = news.fetch_headlines(["AAA"])
    assert out.values.tolist() == [["AAA", NOON, "From RSS", "", "https://example.com/r"]]


def test_empty_result(monkeypatch):
    fake_sources(monkeypatch, {})
    out = news.fetch_headlines(["AAA"])
    assert out.empty
    assert_contract_dtypes(out)
    assert news.score_headlines(out)["score"].dtype == "float64"
    summary = news.summarise_sentiment(out, pd.Timestamp("2024-03-01"), Config())
    assert summary.empty
    assert summary.index.name == "ticker"
    assert summary["sentiment"].dtype == "float64"
    assert summary["n_headlines"].dtype == "int64"


def test_lexicon():
    assert score("Company beats estimates") > 0
    assert score("Company misses estimates, analyst downgrade") < 0
    assert score("Company shares outstanding") == pytest.approx(0, abs=0.05)
    assert news._analyser() is news._analyser()


def test_window_boundaries():
    frame = headlines(
        [
            ("A", "2024-03-03 23:59:59", "at start, excluded"),
            ("A", "2024-03-04 00:00:00", "just inside"),
            ("A", "2024-03-10 23:59:59", "end of day"),
            ("A", "2024-03-11 00:00:00", "next day, excluded"),
            ("B", "2024-01-01", "stale"),
        ]
    )
    out = news.summarise_sentiment(frame, pd.Timestamp("2024-03-10"), Config())
    assert out["n_headlines"].to_dict() == {"A": 2, "B": 0}
    assert out.loc["B", "sentiment_label"] == "insufficient"


def test_non_midnight_and_aware_asof():
    frame = headlines([("A", "2024-03-10 12:00:00", "noon")])
    for asof, count in [("12:00:00", 1), ("11:59:59", 0)]:
        for tz in [None, "UTC"]:
            out = news.summarise_sentiment(
                frame, pd.Timestamp(f"2024-03-10 {asof}", tz=tz), Config()
            )
            assert out.loc["A", "n_headlines"] == count


def test_labels_and_insufficient():
    titles = {
        "UP": ["Stock surges", "Company beats estimates", "Analyst upgrade"],
        "DOWN": ["Stock plunges", "Bankruptcy filing", "Analyst downgrade"],
        "FLAT": ["Annual meeting held", "Company files report", "New office opens"],
        "FEW": ["Stock surges", "Stock soars"],
    }
    frame = headlines([(t, "2024-03-01", title) for t, ts in titles.items() for title in ts])
    out = news.summarise_sentiment(frame, pd.Timestamp("2024-03-01"), Config())
    assert out["sentiment_label"].to_dict() == {
        "UP": "positive",
        "DOWN": "negative",
        "FLAT": "neutral",
        "FEW": "insufficient",
    }
    assert pd.isna(out.loc["FEW", "sentiment"])
    assert out.loc["FEW", "n_headlines"] == 2
    assert out["sentiment"].dropna().between(-1, 1).all()


def test_snapshot_dedupes_across_calls(tmp_path):
    path = tmp_path / "new" / "headlines.csv"
    first = headlines([("NA", "2024-03-01", "One, with comma"), ("B", "2024-03-01", "Two")])
    second = headlines(
        [
            ("NA", "2024-03-02", "One, with comma"),
            ("B", "2024-03-02", "Three"),
            ("B", "2024-03-02", "Three"),
        ]
    )
    assert news.save_snapshot(first, path) == 2
    assert news.save_snapshot(second, path) == 1
    assert news.save_snapshot(second, path) == 0
    saved = pd.read_csv(path, keep_default_na=False)
    assert list(saved.columns) == [*news.COLUMNS, "fetched_at"]
    assert saved["title"].tolist() == ["One, with comma", "Two", "Three"]
    assert str(pd.to_datetime(saved["fetched_at"]).dt.tz) == "UTC"


@pytest.mark.network
def test_fetch_headlines_live():
    out = news.fetch_headlines(["AAPL"])
    assert not out.empty
    assert_contract_dtypes(out)


def test_a_saved_snapshot_reads_back(tmp_path):
    when = pd.Timestamp("2026-01-05 14:30", tz="UTC")
    row = ("AAA", when, "NA", "", "https://example.com")  # "NA" is text, not a gap
    path = tmp_path / "headlines.csv"
    news.save_snapshot(pd.DataFrame([row], columns=news.COLUMNS), path)
    saved = news.read_snapshot(path).iloc[0]
    assert (saved["published"], saved["title"], saved["publisher"]) == (when, "NA", "")
    assert saved["fetched_at"] > when


def test_each_evening_needs_a_collection(tmp_path):
    collected = pd.DatetimeIndex(
        [
            "2026-12-30 01:10",  # 20:10 on the 29th in New York
            "2026-12-31 14:00",  # the 30th's, made up the next morning
            "2027-01-01 23:00",  # 18:00 on the 1st
        ],
        tz="UTC",
    )
    early, late = (pd.Timestamp(f"2027-01-02 {time}", tz="UTC") for time in ("22:59", "23:00"))
    missed = [pd.Timestamp("2026-12-31")]
    assert news.missed_collections(collected, early) == missed
    assert not news.collection_due(collected, early)
    assert news.missed_collections(collected, late) == [*missed, pd.Timestamp("2027-01-02")]
    assert news.collection_due(collected, late)

    path = tmp_path / "new" / "collections.csv"
    nothing = news.read_collections(path)
    assert news.collection_due(nothing, late) and news.missed_collections(nothing, late) == []
    news.log_collection(path, 60, 5)
    news.log_collection(path, 60, 0)
    now = pd.Timestamp.now(tz="UTC")
    assert len(news.read_collections(path)) == 2
    assert not news.collection_due(news.read_collections(path), now)
