"""Compare page: up to four names rebased, their falls and what moves with them."""

import pandas as pd
import streamlit as st

from app_pages import saving
from app_pages.view import View, cut_to_span
from stockrec import views
from ui import charts
from ui.components import Figure, chart, figures, pick

MAX_COMPARED = 4
MAX_HEATMAP_NAMES = 24
NEIGHBOURS = 5  # similar stocks shown for each chosen name


def render(view: View) -> None:
    chosen, span = _controls(view)
    if len(chosen) < 2:
        st.info("Pick at least two tickers to compare them.")
        return
    close = _shared_history(view, chosen, span)
    if len(close) < 2 or close.iloc[0].isna().any():
        st.info("These names share too little price history. Try others.")
        return
    _rebased_prices(view, chosen, close)
    falls = _falls(view, close)
    corr = _correlations(view, chosen)
    saving.save_comparison(view, close, falls, corr)


def _controls(view: View) -> tuple[list[str], str]:
    stocks = list(view.table.index.sort_values())
    tickers = sorted({*stocks, *view.prices_only})
    default = [ticker for ticker in view.watch if ticker in stocks][:3] or stocks[:2]
    # Drop names that are not in this source, for example after switching sources.
    wanted = st.session_state.get("compare", default)
    st.session_state["compare"] = [ticker for ticker in wanted if ticker in tickers]
    with st.container(horizontal=True, gap="medium", vertical_alignment="bottom"):
        chosen = st.multiselect(
            "Tickers (up to 4)",
            tickers,
            max_selections=MAX_COMPARED,
            key="compare",
            width=520,
            persist_state="session",
        )
        span = pick("Window", ["2023 on", "1Y", "6M"], "2023 on", "compare_span")
    return chosen, span


def _shared_history(view: View, chosen: list[str], span: str) -> pd.DataFrame:
    """Closes of the chosen names and benchmark, from the first date they all have one."""
    names = list(dict.fromkeys([*chosen, view.data.benchmark]))
    close = cut_to_span(view.data.all_close[names], span)
    return close.loc[close.notna().all(axis=1).idxmax() :]


def _rebased_prices(view: View, chosen: list[str], close: pd.DataFrame) -> None:
    rebased = 100 * close / close.iloc[0]
    figures(*(Figure(ticker, f"{rebased[ticker].iloc[-1] / 100 - 1:+.1%}") for ticker in chosen))
    fig = charts.lines(
        rebased,
        "Price, rebased",
        f"100 on {close.index[0]:%d %b %Y}.",
        view.data.benchmark,
        mode=view.mode,
        synthetic=view.data.synthetic,
    )
    chart(fig, "rebased", "Rebased prices of the chosen names", rebased)


def _falls(view: View, close: pd.DataFrame) -> pd.DataFrame:
    """Draw and return each name's fall from its highest close."""
    falls = views.drawdown(close)
    fig = charts.lines(
        falls,
        "Fall from the highest close",
        "Within this window.",
        view.data.benchmark,
        percent=True,
        mode=view.mode,
        synthetic=view.data.synthetic,
    )
    chart(fig, "falls", "Drawdown of the chosen names", falls)
    return falls


def _correlations(view: View, chosen: list[str]) -> pd.DataFrame:
    """Draw and return correlations of the chosen names, close neighbours and the watchlist."""
    close, benchmark = view.data.all_close, view.data.benchmark
    cluster = [*chosen]
    for ticker in chosen:
        cluster.extend(view.data.closest(ticker, NEIGHBOURS).index)
    cluster.extend(view.watch)
    cluster = [ticker for ticker in dict.fromkeys(cluster) if ticker in close.columns]
    corr = views.cluster_corr(close, cluster[:MAX_HEATMAP_NAMES], benchmark)
    fig = charts.heatmap(corr, mode=view.mode, synthetic=view.data.synthetic)
    chart(fig, "heatmap", "Correlation heatmap", corr)
    return corr
