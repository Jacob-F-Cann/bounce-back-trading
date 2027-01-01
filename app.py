"""Streamlit entry point: page setup, sidebar, header and routing.

stockrec calculates, ui/ draws and app_pages/ loads and arranges.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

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
    selected_stock,
    sidebar,
    stock,
    today,
    valuation,
    visualizations,
    watchlist,
)
from app_pages.view import View, build_view
from ui import appearance
from ui.styles import menu_icons_css, page_css

NAME = "Bounce Back Trading"
ASSETS = Path(__file__).parent / "ui" / "assets"


class Page(NamedTuple):
    render: Callable[[View], None]
    icon: str  # a Material Symbols name, drawn beneath the title in the menu


PAGES = {
    "Market": Page(market.render, "monitoring"),
    "Today": Page(today.render, "today"),
    "Watchlist": Page(watchlist.render, "star"),
    "Screener": Page(screener.render, "filter_alt"),
    "Stock": Page(stock.render, "candlestick_chart"),
    "Compare": Page(compare.render, "compare_arrows"),
    "Valuation": Page(valuation.render, "request_quote"),
    "Models": Page(models.render, "psychology"),
    "Visualizations": Page(visualizations.render, "account_tree"),
    "Evidence": Page(evidence.render, "fact_check"),
    "Equations": Page(equations.render, "function"),
}
STALE_AFTER_DAYS = 7


def load_dataset(source: str, controls) -> loading.Dataset | None:
    """Load the source, or show a message instead of a traceback and return None."""
    try:
        watchlist, tickers = loading.read_ticker_lists(source)
        if source == loading.REAL:
            with controls:
                sidebar.refresh_buttons(source, tickers, watchlist)
        return loading.read_dataset(source, tickers, watchlist)
    except Exception as exc:
        st.error(f"Could not analyse these prices: {exc}")
        return None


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


class Places(NamedTuple):
    """Containers drawn before the data is loaded and filled after."""

    controls: DeltaGenerator  # top of the sidebar
    facts: DeltaGenerator  # bottom of the sidebar
    price_date: DeltaGenerator  # beside the title


def draw(page: str, source: str, look: appearance.Look, places: Places) -> None:
    """Load the data, then draw the rest of the sidebar and the chosen page."""
    dataset = load_dataset(source, places.controls)
    if dataset is None:
        return
    places.price_date.caption(f"{dataset.source} · as of {dataset.analysis.asof:%d %b %Y}")
    ai_group = loading.read_ai_group(dataset.stocks)
    with places.controls:
        finder = st.container()  # above the watchlist, whose names it also offers
        watch = sidebar.watchlist_picker(dataset, ai_group)
        with finder:
            sidebar.stock_finder(dataset, watch)
    with places.facts:
        sidebar.test_answers(dataset.analysis)
        sidebar.about_data(dataset)
    view = build_view(dataset, watch, ai_group, look.mode)
    selected_stock.line(view, page)
    data_warnings(dataset)
    view = replace(view, run_id=saving.save_run(view), explain=look.explain)
    guide.intro(page, look.explain)
    PAGES[page].render(view)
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
        look = appearance.picker()
        facts = st.container()
    theme_changed = appearance.apply(look)
    st.html(page_css(look.mode) + menu_icons_css([each.icon for each in PAGES.values()]))
    with controls:
        source = sidebar.source_picker()
    page, price_date = header()  # before the slow work, so that the menu shows at once
    draw(page, source, look, Places(controls, facts, price_date))
    if theme_changed:
        st.rerun()  # Last, because an earlier rerun would reset the widgets not yet drawn.


main()
