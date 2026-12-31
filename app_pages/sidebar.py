"""The sidebar: which prices, find a stock, the watchlist, the tests' answers and the data."""

import streamlit as st

from app_pages import guide, loading
from ui.components import go_to

REPOSITORY = "https://github.com/Jacob-F-Cann/bounce-back-trading"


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


def _open_found() -> None:
    """Open the stock just picked and empty the box for the next search."""
    if ticker := st.session_state["find"]:
        go_to("Stock", ticker=ticker, find=None)


def stock_finder(dataset: loading.Dataset, watch: list[str]) -> None:
    """Jump to any loaded name from any page."""
    loaded = {*dataset.stocks, *(ticker for ticker in watch if ticker in dataset.all_close)}
    st.selectbox(
        "Find a stock",
        sorted(loaded),
        index=None,
        placeholder="Type a ticker",
        key="find",
        on_change=_open_found,
    )


def watchlist_picker(dataset: loading.Dataset, ai_group: list[str]) -> list[str]:
    """The session's watchlist, upper-cased and without repeats."""
    key = f"watch_{dataset.source}"
    chosen = st.multiselect(
        "Watchlist",
        list(dict.fromkeys([*dataset.stocks, *dataset.default_watchlist])),
        default=dataset.default_watchlist,
        key=key,
        accept_new_options=True,
        persist_state="session",
    )
    watch = list(dict.fromkeys(ticker.strip().upper() for ticker in chosen))
    _watchlist_tools(key, watch, dataset.default_watchlist, ai_group)
    unchanged = "" if dataset.synthetic else " watchlist.txt is unchanged."
    st.caption(f"Changes last for this session only.{unchanged}")
    loaded = {*dataset.close, *dataset.extra_close}
    if missing := [ticker for ticker in watch if ticker not in loaded]:
        st.caption(f"{', '.join(missing)}: not in the loaded data.")
    return watch


def _watchlist_tools(key: str, watch: list[str], default: list[str], ai_group: list[str]) -> None:
    """Replace the whole watchlist at once, or save it as a file."""
    lists = {"Starting list": default, "AI group": ai_group, "Empty": []}
    if not ai_group:
        del lists["AI group"]

    def replace_watchlist() -> None:
        st.session_state[key] = lists[st.session_state["watch_menu"]]

    with st.container(horizontal=True):
        st.menu_button(
            "Switch list",
            list(lists),
            key="watch_menu",
            icon=":material/playlist_add_check:",
            on_click=replace_watchlist,
        )
        st.download_button(
            "Save",
            "\n".join(watch) + "\n",
            "watchlist.txt",
            "text/plain",
            icon=":material/download:",
            help="One ticker per line, the format the app reads.",
            on_click="ignore",
        )


def test_answers(analysis) -> None:
    """The three questions with today's verdict, visible from every page."""
    with st.expander("What the tests say", icon=":material/fact_check:"):
        for question, answer in guide.answers(analysis).items():
            st.markdown(f"{question} :{answer.colour}-badge[{answer.verdict}]")
        st.button("See the evidence", key="see_evidence", on_click=go_to, args=("Evidence",))


def about_data(dataset: loading.Dataset) -> None:
    dates = dataset.close.index
    with st.expander("About this data", icon=":material/database:"):
        st.table(
            {
                "Prices": "Simulated" if dataset.synthetic else "Yahoo Finance",
                "Stocks": f"{len(dataset.stocks)}",
                "From": f"{dates.min():%d %b %Y}",
                "To": f"{dataset.analysis.asof:%d %b %Y}",
            }
        )
        st.link_button("Code on GitHub", REPOSITORY, icon=":material/code:")
