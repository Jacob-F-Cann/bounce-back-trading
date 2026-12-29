"""The Stock page's headline section: fetching, tone chart and table. Display only."""

import pandas as pd
import streamlit as st

from app_pages import loading
from app_pages.view import View
from stockrec import news
from ui import charts
from ui.components import chart, table_of


def render(view: View, ticker: str, row: pd.Series) -> None:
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
    own = news.score_headlines(own).sort_values("published", ascending=False)
    _tone_caption(view, row)
    left, right = st.columns([1, 2], gap="medium")
    with left:
        fig = charts.news_tone(own, mode=view.mode, synthetic=view.data.synthetic)
        chart(fig, "tone", f"Headline tone for {ticker}")
    with right:
        _headline_table(own)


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


def _tone_caption(view: View, row: pd.Series) -> None:
    caption = (
        f"Tone: {row['sentiment_label']}, {row['n_headlines']} recent headlines. "
        "Display only; it never changes the ranking."
    )
    if view.data.synthetic:
        caption = f"Invented headlines, labelled synthetic. {caption}"
    st.caption(caption)


def _headline_table(headlines: pd.DataFrame) -> None:
    # Feed links are untrusted: only web addresses are shown.
    safe_urls = headlines["url"].where(headlines["url"].str.match(r"(?i)https?://"), None)
    columns = ["published", "title", "score", "url"]
    table_of(headlines.assign(url=safe_urls)[columns], hide_index=True)
