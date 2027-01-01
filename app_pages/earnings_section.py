"""Stock page section: how far one stock has moved around its results filings."""

import pandas as pd
import streamlit as st

from app_pages.view import View
from stockrec import earnings_moves
from ui import charts
from ui.components import Figure, chart, figures

FEWEST_REPORTS = 8
SHOWN = 8  # reports in the chart
NOTE = (
    "A move runs from the close before the filing to the close after it. The usual range is the "
    "80% range that the 3 months before implied, so ordinary moves pass it about one time in "
    "five. This describes the past. It is not a forecast, and it says nothing about direction."
)


def render(view: View, ticker: str, close: pd.Series) -> None:
    """Nothing for a name without filing dates, such as a fund, an index or a coin."""
    filed = view.data.earnings
    if filed is None or ticker not in set(filed["ticker"]):
        return
    st.subheader(f"How {ticker} moves around earnings")
    moves = earnings_moves.two_day_moves(close, filed.loc[filed["ticker"] == ticker, "date"])
    summary = earnings_moves.summary(moves)
    if summary.reports < FEWEST_REPORTS:
        st.caption(f"Too few reports with prices: {summary.reports}, and {FEWEST_REPORTS} needed.")
        return
    figures(
        Figure("Typical move", f"{summary.typical:.1%}", "Half the reports moved it more."),
        Figure("At other times", f"{summary.typical_other:.1%}", "Typical move over two days."),
        Figure(
            "Beyond usual",
            f"{summary.beat:.0%}",
            "Share of reports that moved it past its usual range. "
            f"At other times: {summary.beat_other:.0%}.",
        ),
        Figure("Reports", f"{summary.reports}", "Filings with enough prices around them."),
        key="earnings",
    )
    last = moves[moves["report"]].iloc[: -SHOWN - 1 : -1][["size", "usual", "beat"]]
    fig = charts.earnings_moves(last, mode=view.mode, synthetic=view.data.synthetic)
    chart(fig, "earnings_moves", f"Size of {ticker}'s move around its last reports", last)
    st.caption(NOTE)
