"""Streamlit entry point: page setup, sidebar, header and routing.

stockrec calculates, ui/ draws and app_pages/ loads and arranges.
"""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from app_pages import (
    compare,
    equations,
    evidence,
    guide,
    loading,
    market,
    models,
    saving,
    screener,
    stock,
    today,
    valuation,
    visualizations,
    watchlist,
)
from app_pages.view import build_view
from ui import appearance
from ui.styles import page_css

NAME = "Bounce Back Trading"
ASSETS = Path(__file__).parent / "ui" / "assets"
PAGES = {
    "Market": market.render,
    "Today": today.render,
    "Watchlist": watchlist.render,
    "Screener": screener.render,
    "Stock": stock.render,
    "Compare": compare.render,
    "Valuation": valuation.render,
    "Models": models.render,
    "Visualizations": visualizations.render,
    "Evidence": evidence.render,
    "Equations": equations.render,
}
STALE_AFTER_DAYS = 7


def source_picker() -> str:
    """The viewer's choice of prices. Online there is only one, so nothing is asked."""
    sources = loading.sources()
    if len(sources) == 1:
        return sources[0]
    return st.segmented_control("Source", sources, default=sources[0], required=True, key="source")


def refresh_buttons(source: str, tickers: tuple[str, ...], watchlist: list[str]) -> None:
    if st.button("Refresh prices", icon=":material/sync:"):
        loading.refresh_prices(source, tickers, watchlist)
    if loading.earnings_need_update() and st.button(
        "Get earnings dates",
        icon=":material/event:",
        help="The 5% day model needs them. From SEC filings; takes about 6 minutes.",
    ):
        with st.spinner("Getting earnings dates from the SEC, about 6 minutes..."):
            loading.update_earnings(source, tickers)


def load_dataset(source: str, controls) -> loading.Dataset | None:
    """Load the source, or show a message instead of a traceback and return None."""
    try:
        watchlist, tickers = loading.read_ticker_lists(source)
        if source == loading.REAL:
            with controls:
                refresh_buttons(source, tickers, watchlist)
        return loading.read_dataset(source, tickers, watchlist)
    except Exception as exc:
        st.error(f"Could not analyse these prices: {exc}")
        return None


def watchlist_picker(dataset: loading.Dataset) -> list[str]:
    """The session's watchlist, upper-cased and without repeats."""
    chosen = st.multiselect(
        "Watchlist",
        list(dict.fromkeys([*dataset.stocks, *dataset.default_watchlist])),
        default=dataset.default_watchlist,
        key=f"watch_{dataset.source}",
        accept_new_options=True,
        persist_state="session",
    )
    watch = list(dict.fromkeys(ticker.strip().upper() for ticker in chosen))
    unchanged = "" if dataset.synthetic else " watchlist.txt is unchanged."
    st.caption(f"Changes last for this session only.{unchanged}")
    loaded = {*dataset.close, *dataset.extra_close}
    if missing := [ticker for ticker in watch if ticker not in loaded]:
        st.caption(f"{', '.join(missing)}: not in the loaded data.")
    return watch


def header():
    """Draw the title and the menu. Return the chosen page and the place for the price date."""
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.markdown(f"### {NAME}", width="content")
        price_date = st.container(width="content")
    page = st.segmented_control(
        "Page",
        list(PAGES),
        default="Market",
        required=True,
        key="page",
        bind="query-params",
        label_visibility="collapsed",
    )
    return page, price_date


def data_warnings(dataset: loading.Dataset) -> None:
    """Say when the data is invented, out of date or incomplete."""
    if dataset.synthetic:
        st.warning(
            "SYNTHETIC DATA: real company names, simulated prices. Nothing here describes the real "
            "companies.",
            icon=":material/science:",
        )
    else:
        age = (pd.Timestamp.now() - dataset.analysis.asof).days
        if age > STALE_AFTER_DAYS:
            st.warning(f"The last price date is {age} days old. Use Refresh prices.")
    if dataset.earnings_problem:
        st.warning(dataset.earnings_problem)


def footer(dataset: loading.Dataset) -> None:
    st.caption("Research output, not financial advice. This tool does not place trades.")
    if not dataset.synthetic:
        st.caption(
            "End-of-day prices from Yahoo Finance; company accounts from Yahoo Finance and SEC "
            "filings. A free, non-commercial project for education, not affiliated with Yahoo."
        )


def draw(page: str, source: str, mode: str, controls, price_date) -> None:
    """Load the data, then draw the rest of the sidebar and the chosen page."""
    dataset = load_dataset(source, controls)
    if dataset is None:
        return
    price_date.caption(f"{dataset.source} · as of {dataset.analysis.asof:%d %b %Y}")
    ai_group = loading.read_ai_group(dataset.stocks)
    with controls:
        watch = watchlist_picker(dataset)
    data_warnings(dataset)
    view = build_view(dataset, watch, ai_group, mode)
    view = replace(view, run_id=saving.save_run(view))
    guide.intro(page)
    PAGES[page](view)
    st.space("small")
    footer(dataset)


def main() -> None:
    st.set_page_config(
        page_title=f"{NAME} · Stock Risk & Opportunity Profiler",
        page_icon=str(ASSETS / "icon.svg"),
        layout="wide",
        initial_sidebar_state=280,
    )
    st.logo(str(ASSETS / "logo.svg"), size=48)
    with st.sidebar:
        controls = st.container()  # above the appearance settings, which are needed first
        mode = appearance.picker()
    theme_changed = appearance.apply(mode)
    st.html(page_css(mode))
    with controls:
        source = source_picker()
    page, price_date = header()  # before the slow work, so that the menu shows at once
    draw(page, source, mode, controls, price_date)
    if theme_changed:
        st.rerun()  # Last, because an earlier rerun would reset the widgets not yet drawn.


main()
