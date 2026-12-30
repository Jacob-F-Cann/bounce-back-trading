"""Today page: what stands out in the watchlist on the last price date. Nothing is a forecast."""

import pandas as pd
import streamlit as st

from app_pages import headlines, loading
from app_pages.view import View
from stockrec import earnings, news, views
from ui import charts
from ui.components import Figure, chart, figures, go_to

UNUSUAL = 2.0  # times a name's usual daily move
MOVERS_DRAWN = 12
MOVERS_WITH_NEWS = 5
NEWS_DAYS = 3
NEWS_PER_NAME = 3
MISSES_SHOWN_FOR = 7  # days


def render(view: View) -> None:
    asof = view.data.analysis.asof
    close = view.data.all_close
    watched = [ticker for ticker in view.watch if ticker in close]
    if not watched:
        st.info("Add names to the watchlist in the sidebar to see them here.")
        return
    traded = [ticker for ticker in watched if view.data.bars(ticker).index[-1] == asof]
    moves = views.daily_moves(close[traded])
    moves = moves.sort_values("times_usual", key=abs, ascending=False)
    unusual = moves[moves["times_usual"].abs() >= UNUSUAL]
    _summary(moves, unusual)
    fig = charts.daily_moves(
        moves.head(MOVERS_DRAWN), mode=view.mode, synthetic=view.data.synthetic
    )
    chart(fig, "daily_moves", "The watchlist's most unusual moves of the day")
    _moves_table(view, moves)
    if closed := [ticker for ticker in watched if ticker not in traded]:
        st.caption(f"No price for {asof:%d %b}, often a local holiday: {', '.join(closed)}.")
    _filings(view)
    _news(view, list(moves.index[:MOVERS_WITH_NEWS]))


def _summary(moves: pd.DataFrame, unusual: pd.DataFrame) -> None:
    figures(
        Figure("Rising", f"{(moves['change'] > 0).sum()} of {len(moves)}"),
        Figure(
            "Unusual moves",
            f"{len(unusual)}",
            f"Moved at least {UNUSUAL:.0f} times as much as on a usual day.",
        ),
        Figure("1-year highs", f"{(moves['mark'] == views.NEW_HIGH).sum()}", "Closing prices."),
        Figure("1-year lows", f"{(moves['mark'] == views.NEW_LOW).sum()}", "Closing prices."),
    )


def _moves_table(view: View, moves: pd.DataFrame) -> None:
    st.subheader("Every watchlist name")
    tickers = list(moves.index)
    percent = ["change", "usual", "from_high"]
    shown = moves.assign(**{name: 100 * moves[name] for name in percent})
    shown["warnings"] = view.table["warnings"].reindex(tickers).fillna("")

    def open_selected_row():
        if chosen := st.session_state["today_rows"].selection.rows:
            go_to("Stock", ticker=tickers[chosen[0]])

    number = st.column_config.NumberColumn
    st.dataframe(
        shown.rename_axis("ticker").reset_index(),
        hide_index=True,
        column_config={
            "ticker": st.column_config.TextColumn("Ticker", pinned=True),
            "last": number("Last price", format="%,.2f"),
            "change": number("Day %", format="%+.1f"),
            "usual": number("Usual day %", format="%.1f"),
            "times_usual": number("Times usual", format="%+.1f"),
            "from_high": number("From 1Y high %", format="%.0f"),
            "mark": "Mark",
            "warnings": "Warnings",
        },
        key="today_rows",
        on_select=open_selected_row,
        selection_mode="single-row",
        alt="Watchlist names, most unusual move first",
    )
    st.caption(
        "A 3% day is large for Walmart and ordinary for Bitcoin, so moves are divided by each "
        "name's usual daily move over the 3 months before. Select a row to open it."
    )


def _filings(view: View) -> None:
    filed = view.data.earnings
    if filed is None or not len(filed):
        return
    due = earnings.upcoming(filed, view.data.close.index)
    due = due[due["ticker"].isin(view.watch)]
    if len(due):
        names = [f"{row.ticker} ({row.date:%a %d %b})" for row in due.itertuples()]
        st.markdown(f"**Earnings filings expected in 14 days (est.):** {', '.join(names)}")


def _news(view: View, tickers: list[str]) -> None:
    """Recent headlines for the biggest movers: invented for the demo, else the saved ones."""
    if not view.data.synthetic:
        _warn_of_missed_collections()
    found = view.headlines if view.data.synthetic else _saved_headlines()
    if found is None or found.empty:
        return
    since = view.data.analysis.asof.tz_localize("UTC") - pd.Timedelta(days=NEWS_DAYS)
    found = found[found["ticker"].isin(tickers) & (found["published"] >= since)]
    if found.empty:
        return
    st.subheader("Headlines for the biggest movers")
    found = found.sort_values("published", ascending=False).groupby("ticker").head(NEWS_PER_NAME)
    headlines.table(headlines.scored(found), with_ticker=True)
    st.caption("A headline near a move did not necessarily cause it.")


def _saved_headlines() -> pd.DataFrame | None:
    if not loading.HEADLINES_FILE.exists():
        return None
    return news.read_snapshot(loading.HEADLINES_FILE)


def _warn_of_missed_collections() -> None:
    """The news test needs regular headlines, so say when a recent day has none."""
    now = pd.Timestamp.now(tz="UTC")
    since = now.tz_localize(None) - pd.Timedelta(days=MISSES_SHOWN_FOR)
    collected = news.read_collections(loading.COLLECTIONS_FILE)
    missed = [f"{day:%a %d %b}" for day in news.missed_collections(collected, now) if day >= since]
    if missed:
        st.warning(
            f"No headlines were collected on the evening of {', '.join(missed)}. Run "
            "`stockrec snapshot-news` soon: older stories drop out of Yahoo's feed."
        )
