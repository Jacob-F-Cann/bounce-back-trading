"""Market page: headline numbers, watchlist, market map, AI group and coming filings."""

import numpy as np
import pandas as pd
import streamlit as st

from app_pages import guide
from app_pages.view import View
from stockrec import earnings, views
from ui import charts
from ui.components import Figure, badges, chart, figures, go_to, pick, table_of
from ui.flags import FROTH, FROTH_TAG

WINDOW_DAYS = {"1D": 1, "1W": 5, "1M": 21, "3M": 63, "1Y": 252}
GROUP_HISTORY_FROM = "2023-01-01"
MAX_TILES = 6
HINDSIGHT_NOTE = (
    "The AI group was chosen today, with hindsight. Its past lead is partly a result "
    "of how it was picked."
)


def render(view: View) -> None:
    guide.start_here(view)
    window = pick("Return window", list(WINDOW_DAYS), "1M", "window")
    returns = views.window_returns(view.data.close, WINDOW_DAYS[window])
    _headline_figures(view, returns, window)
    _watchlist_tiles(view, returns, window)
    _market_map(view, returns, window)
    _group_comparison(view)
    _upcoming_filings(view)


def _headline_figures(view: View, returns: pd.Series, window: str) -> None:
    analysis, benchmark = view.data.analysis, view.data.benchmark
    summary = views.market_summary(returns, benchmark, analysis.features["dist_sma_200"], FROTH)
    warned = (view.table["warnings"] != "").sum()
    figures(
        Figure("As of", f"{analysis.asof:%d %b %y}", "Last price date."),
        Figure("Rising", f"{summary.rising:.0%}", f"Share of stocks up over {window}."),
        Figure(
            "Median stock",
            f"{summary.median_return:+.1%}",
            f"The middle stock's {window} return: half did better.",
        ),
        Figure("Benchmark", f"{summary.benchmark_return:+.1%}", f"{benchmark}, {window} return."),
        Figure("With a warning", f"{warned}", "Names with any warning."),
        Figure(
            "Frothy",
            f"{summary.frothy_share:.0%}",
            f"Share of stocks {FROTH_TAG}: they have run up a lot.",
        ),
    )


def _watchlist_tiles(view: View, returns: pd.Series, window: str) -> None:
    """A tile for each of the first few watchlist names and a table for the rest."""
    st.subheader("Your watchlist")
    mine = view.table.loc[[ticker for ticker in view.watch if ticker in view.table.index]]
    if mine.empty:
        st.info("Add names to the watchlist in the sidebar to see them here.")
    with st.container(horizontal=True, key="tiles"):
        for ticker, row in mine.head(MAX_TILES).iterrows():
            _tile(ticker, row, view.data.close[ticker], returns[ticker], window)
    if len(mine) > MAX_TILES:
        table_of(mine.iloc[MAX_TILES:][["ret_63", "warnings"]])


def _tile(ticker: str, row: pd.Series, close: pd.Series, change: float, window: str) -> None:
    with st.container(key=f"card_tile_{ticker}", width="stretch"):
        st.metric(
            ticker,
            f"{close.iloc[-1]:,.2f}",
            f"{change:+.1%} {window}" if pd.notna(change) else None,
            delta_color="blue" if change >= 0 else "orange",
            chart_data=close.tail(63).dropna().tolist(),
            chart_type="area",
        )
        with st.container(height=84, border=False):
            badges(row)
        st.button(
            f"Open {ticker}",
            key=f"open_{ticker}",
            icon=":material/arrow_forward:",
            width="stretch",
            on_click=go_to,
            args=("Stock",),
            kwargs={"ticker": ticker},
        )


def _market_map(view: View, returns: pd.Series, window: str) -> None:
    """Treemap sized by dollar volume and coloured by return."""
    size = view.data.analysis.features["dollar_vol_21"]
    tree = pd.DataFrame({"size": size, "ret": returns.reindex(size.index)})
    tree = tree.join(view.table[["group", "warnings"]])
    fig = charts.treemap(tree, window, mode=view.mode, synthetic=view.data.synthetic)
    values = tree.sort_values("ret", ascending=False)
    chart(fig, "treemap", f"Treemap of {window} returns by group", values)


def _group_comparison(view: View) -> None:
    if not view.ai_group:
        st.caption("No AI group. Add tickers, one per line, to ai_group.txt to compare them.")
        return
    close = view.data.close
    since = close[close.index >= GROUP_HISTORY_FROM]
    if len(since) <= 1:
        return
    index = views.group_index(since, view.ai_group, view.data.benchmark)
    fig = charts.lines(
        index,
        "AI group vs the rest",
        "Equal weight, rebalanced daily, 100 at the start.",
        view.data.benchmark,
        mode=view.mode,
        synthetic=view.data.synthetic,
    )
    chart(fig, "groups", "AI group, other stocks and benchmark, indexed", index)
    if view.data.synthetic:
        st.caption(f"This is an example group of invented names. {HINDSIGHT_NOTE}")
    else:
        st.caption(HINDSIGHT_NOTE)


def _upcoming_filings(view: View) -> None:
    """Filings expected soon, watchlist names first."""
    filed = view.data.earnings
    if filed is None or not len(filed):
        return
    due = earnings.upcoming(filed, view.data.close.index)
    due = due[due["ticker"].isin(view.table.index)]
    st.subheader("Filings in the next 14 days")
    if due.empty:
        st.caption("None expected.")
        return
    watched = due["ticker"].isin(view.watch)
    due["Expected"] = due["date"].dt.strftime("%a %d %b") + " (est.)"
    due["Watchlist"] = np.where(watched, "on your watchlist", "")
    due = due.sort_values("Watchlist", ascending=False, kind="stable")
    columns = ["ticker", "Expected"]
    if watched.any():
        columns.append("Watchlist")
    table_of(due[columns], hide_index=True, width=560)
