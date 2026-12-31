"""The one stock the viewer has selected: its picker, and the line that names it on every page."""

import streamlit as st

from app_pages.view import View
from ui.components import go_to

KEY = "ticker"  # in the session and in the page's address
WHOLE_PAGE = "This page is about it."
# What each page covers, so that the line never suggests more than is true.
APPLIES_TO = {
    "Market": "This page covers every stock.",
    "Today": "This page covers your whole watchlist.",
    "Watchlist": "This page covers your whole watchlist.",
    "Screener": "This page covers every stock.",
    "Stock": WHOLE_PAGE,
    "Compare": "This page covers the stocks chosen below.",
    "Valuation": WHOLE_PAGE,
    "Models": "One section is about it, near the end. The rest covers every stock.",
    "Visualizations": "This page uses a made-up example.",
    "Evidence": "This page covers every stock.",
    "Equations": "This page applies to every stock.",
}
USED_ON = ("Stock", "Valuation", "Models")


def _choices(view: View) -> list[str]:
    return sorted({*view.table.index, *view.prices_only})


def _default(view: View) -> str:
    """The first watchlist name that the models score, else the first stock."""
    stocks = list(view.table.index.sort_values())
    return next((ticker for ticker in view.watch if ticker in stocks), stocks[0])


def current(view: View) -> str:
    """The selected stock. The address counts too, before any page has drawn the picker."""
    chosen = st.session_state.get(KEY, st.query_params.get(KEY))
    return chosen if chosen in _choices(view) else _default(view)


def picker(view: View) -> str:
    """Choose the stock. The Stock, Valuation and Models pages share the choice."""
    tickers, first = _choices(view), _default(view)
    if st.session_state.get(KEY, first) not in tickers:
        st.session_state[KEY] = first
    # Session state, once set, wins; a second default would make Streamlit complain.
    index = 0 if KEY in st.session_state else tickers.index(first)
    return st.selectbox(
        "Selected stock",
        tickers,
        index=index,
        key=KEY,
        width=260,
        bind="query-params",
        persist_state="session",
    )


def line(view: View, page: str) -> None:
    """Name the selected stock, and say whether this page is about it."""
    example = page == "Valuation" and view.data.synthetic
    used = page in USED_ON and not example
    applies = "This page uses an invented example company instead." if example else APPLIES_TO[page]
    with st.container(
        border=True,
        horizontal=True,
        vertical_alignment="center",
        gap="small",
        key="selected_stock",
    ):
        st.markdown("Selected stock", width="content")
        st.badge(
            current(view), icon=":material/candlestick_chart:", color="blue" if used else "gray"
        )
        st.caption(applies, width="content")
        if page != "Stock":
            st.button(
                "Open",
                key="open_selected",
                type="tertiary",
                icon=":material/arrow_forward:",
                on_click=go_to,
                args=("Stock",),
                kwargs={KEY: current(view)},
            )
