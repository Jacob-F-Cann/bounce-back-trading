"""Compare page: up to four names rebased, their falls and what moves with them."""

import pandas as pd
import streamlit as st

from app_pages import saving
from app_pages.view import View, cut_to_span
from stockrec import currency, exposure, views
from ui import charts
from ui.components import Figure, chart, figures, pick

MAX_COMPARED = 4
MAX_HEATMAP_NAMES = 24
NEIGHBOURS = 5  # similar stocks shown for each chosen name
AS_LISTED, CANADIAN = "As listed", "Canadian dollars"


def render(view: View) -> None:
    chosen, span, shown_in = _controls(view)
    if len(chosen) < 2:
        st.info("Pick at least two tickers to compare them.")
        return
    listed = _shared_history(view, chosen, span)
    close = _in_canadian(view, listed) if shown_in == CANADIAN else listed
    if len(close) < 2 or close.iloc[0].isna().any():
        st.info("These names share too little price history. Try others.")
        return
    shown = [ticker for ticker in chosen if ticker in close]
    _rebased_prices(view, shown, close)
    _falls(view, close)
    corr = _correlations(view, chosen)
    # The database holds prices as listed, whatever the page shows.
    saving.save_comparison(view, listed, views.drawdown(listed), corr)


def _controls(view: View) -> tuple[list[str], str, str]:
    stocks = list(view.table.index.sort_values())
    tickers = sorted({*stocks, *view.prices_only})
    default = [ticker for ticker in view.watch if ticker in stocks][:3] or stocks[:2]
    # Drop names that are not in this source, for example after switching sources.
    wanted = st.session_state.get("compare", default)
    kept = [ticker for ticker in wanted if ticker in tickers]
    st.session_state["compare"] = kept if kept or not wanted else default
    with st.container(horizontal=True, gap="medium", vertical_alignment="bottom"):
        chosen = st.multiselect(
            "Tickers (up to 4)",
            tickers,
            max_selections=MAX_COMPARED,
            key="compare",
            width=360,
            persist_state="session",
        )
        span = pick("Window", ["2023 on", "1Y", "6M"], "2023 on", "compare_span")
        shown_in = pick("Prices", [AS_LISTED, CANADIAN], AS_LISTED, "compare_currency")
    return chosen, span, shown_in


def _shared_history(view: View, chosen: list[str], span: str) -> pd.DataFrame:
    """Closes of the chosen names and benchmark, from the first date they all have one."""
    names = list(dict.fromkeys([*chosen, view.data.benchmark]))
    close = cut_to_span(view.data.all_close[names], span)
    return close.loc[close.notna().all(axis=1).idxmax() :]


def _in_canadian(view: View, close: pd.DataFrame) -> pd.DataFrame:
    """The closes in Canadian dollars, from the first date with an exchange rate."""
    ticker = view.data.yardsticks[exposure.DOLLAR]
    rates = view.data.extra_close
    if ticker not in rates:
        st.warning("No exchange rate is loaded, so prices are shown as listed.")
        return close
    converted = currency.in_canadian_dollars(close, rates[ticker].reindex(close.index))
    if left_out := [name for name in close if name not in converted]:
        st.warning(f"Left out, because their currency is not known: {', '.join(left_out)}.")
    st.caption("US prices are multiplied by the day's exchange rate. No fees are included.")
    return converted.loc[converted.notna().all(axis=1).idxmax() :]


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


def _falls(view: View, close: pd.DataFrame) -> None:
    """Draw each name's fall from its highest close."""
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
