"""The Stock page's headline section: fetching, tone chart and table. Display only."""

import pandas as pd
import streamlit as st

from app_pages import loading
from app_pages.view import View
from stockrec import finbert, news
from ui import charts
from ui.components import chart, table_of


def render(view: View, ticker: str) -> None:
    st.subheader("Headlines")
    if view.data.source == loading.REAL:
        if st.button(f"Fetch headlines for {ticker}", icon=":material/refresh:"):
            _fetch(ticker)
    own = view.headlines
    if own is not None:
        own = own[own["ticker"] == ticker]
    if own is None or own.empty:
        st.caption("No headlines loaded.")
        return
    _tone_caption(view, ticker, own)
    own = scored(own).sort_values("published", ascending=False)
    left, right = st.columns([1, 2], gap="medium")
    with left:
        drawn = own.assign(score=own["finbert"]) if "finbert" in own else own
        fig = charts.news_tone(drawn, mode=view.mode, synthetic=view.data.synthetic)
        chart(fig, "tone", f"Headline tone for {ticker}")
    with right:
        table(own)


def scored(headlines: pd.DataFrame) -> pd.DataFrame:
    """The headlines with their word-list score, and FinBERT's if it is installed."""
    out = news.score_headlines(headlines)
    if finbert.is_installed():
        out["finbert"] = _finbert_tone(tuple(out["title"]))
    return out


def _fetch(ticker: str) -> None:
    """Fetch and save this ticker's headlines, then rerun so the ranking table shows them."""
    try:
        found = news.fetch_headlines([ticker])
        if found.empty:
            raise ValueError("no headlines came back")
        news.save_snapshot(found, loading.HEADLINES_FILE)
        st.session_state.setdefault("news", {})[ticker] = found
        st.rerun()
    except Exception as exc:  # display-only: the page must still work
        st.warning(f"Headline fetch failed: {exc}")


@st.cache_data(ttl=loading.KEEP_FOR, show_spinner="FinBERT is reading the headlines...")
def _finbert_tone(titles: tuple[str, ...]) -> list[float]:
    return finbert.score_titles(list(titles))["tone"].tolist()


def _tone_caption(view: View, ticker: str, own: pd.DataFrame) -> None:
    """The recent tone by word list, and what the two scores are."""
    end = view.data.analysis.asof if view.data.synthetic else pd.Timestamp.now(tz="UTC")
    recent = news.summarise_sentiment(own, end, view.data.cfg).loc[ticker]
    caption = (
        f"Tone by word list: {recent['sentiment_label']}, {recent['n_headlines']} recent "
        "headlines. Display only; it never changes the ranking."
    )
    if finbert.is_installed():
        caption += (
            " The chart shows FinBERT, a language model trained on financial text: -1 is "
            "negative, +1 positive. It reads wording and does not forecast prices."
        )
    if view.data.synthetic:
        caption = f"Invented headlines, labelled synthetic. {caption}"
    st.caption(caption)


def table(headlines: pd.DataFrame, with_ticker: bool = False) -> None:
    # Feed links are untrusted: only web addresses are shown.
    safe_urls = headlines["url"].where(headlines["url"].str.match(r"(?i)https?://"), None)
    columns = ["published", "title", "finbert", "score", "url"]
    shown = ["ticker"] * with_ticker + [column for column in columns if column in headlines]
    table_of(headlines.assign(url=safe_urls)[shown], hide_index=True)
