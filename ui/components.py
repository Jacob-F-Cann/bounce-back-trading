"""Streamlit pieces that more than one page uses."""

from typing import NamedTuple

import pandas as pd
import streamlit as st

from ui import theme
from ui.flags import FROTH_NOTE, FROTH_TAG, WARNINGS, active_warnings


def _share_bar(label: str, help: str | None = None):
    return st.column_config.ProgressColumn(
        label, min_value=0, max_value=1, format="%.2f", help=help
    )


def _percent(label: str, help: str | None = None):
    """A whole-number percentage; `_for_display` turns the fractions into percentages."""
    return st.column_config.NumberColumn(label, format="%.0f%%", help=help)


# Fractions in the data, shown as whole percentages.
PERCENT_COLUMNS = {
    "jump_prob": _percent("5% day chance", "The model's chance of a 5% day next week."),
    "risk_prob": _percent(
        "High volatility chance", "The model's chance of being in the most volatile fifth."
    ),
    "ret_63": _percent("3M return"),
    "vol_63": _percent("Volatility", "How much the price has swung in 3 months, annualised."),
    "mom_12_1": _percent("Past-year return", "Skips the last month, as momentum studies do."),
    "predicted": _percent("Model said"),
    "observed": _percent("Happened"),
}


COLUMNS = {
    "rank": st.column_config.NumberColumn("Rank", width="small"),
    "ticker": st.column_config.TextColumn("Ticker", pinned=True),
    "group": "Group",
    "final_score": _share_bar(
        "Score", "The formula's score plus likeness to your watchlist. Not a forecast."
    ),
    "correlation": _share_bar("Correlation"),
    "n": st.column_config.NumberColumn("Cases", format="%,d"),
    "warnings": st.column_config.TextColumn("Warnings", width="medium"),
    "similar_to": "Moves like",
    "reasons": st.column_config.TextColumn("Reasons", width="large"),
    "published": st.column_config.DateColumn("Date", format="D MMM", width="small"),
    "title": st.column_config.TextColumn("Headline", width="large"),
    "score": st.column_config.NumberColumn("Word list", format="%+.2f", width="small"),
    "finbert": st.column_config.NumberColumn("FinBERT", format="%+.2f", width="small"),
    "url": st.column_config.LinkColumn("Link", display_text="open", width="small"),
    **PERCENT_COLUMNS,
}


class Figure(NamedTuple):
    """One headline number."""

    label: str
    value: str
    help: str | None = None


def figures(*items: Figure, key: str = "headline") -> None:
    """A row of headline numbers. A page with two rows gives each its own `key`."""
    with st.container(horizontal=True, key=f"figures_{key}"):
        for item in items:
            st.metric(item.label, item.value, help=item.help, width=170)


def badges(row: pd.Series) -> None:
    """The warnings and frothy tag for one stock, or a note that there are none."""
    active = active_warnings(row)
    with st.container(horizontal=True, gap="small"):
        for column in active:
            warning = WARNINGS[column]
            st.badge(warning.label, icon=warning.icon, color="orange", help=warning.explanation)
        if row["frothy"]:
            st.badge(FROTH_TAG, icon=":material/trending_up:", color="gray", help=FROTH_NOTE)
        if active:
            return
        if any(column in row and pd.notna(row[column]) for column in WARNINGS):
            st.caption("No active warning. This does not mean low risk.")
        else:
            st.caption("Not enough history to check.")


def chart(fig, key: str, alt: str, values=None, **selection):
    """Draw a figure, with its numbers in a popover when `values` is given.

    `selection` is passed on to st.plotly_chart; the chart's event is returned.
    """
    event = st.plotly_chart(fig, theme=None, config=theme.CONFIG, key=key, alt=alt, **selection)
    if values is not None:
        with st.popover("Values", icon=":material/table_view:", type="tertiary"):
            st.dataframe(_for_display(values), width=560, column_config=COLUMNS)
    return event


def _for_display(values):
    """The same table with PERCENT_COLUMNS times 100."""
    if not isinstance(values, pd.DataFrame):
        return values
    shares = [column for column in PERCENT_COLUMNS if column in values]
    return values.assign(**{column: 100 * values[column] for column in shares})


def table_of(frame: pd.DataFrame, **options):
    """st.dataframe with the app's column names and formats."""
    return st.dataframe(_for_display(frame), column_config=COLUMNS, **options)


def download(label: str, frame: pd.DataFrame, file_name: str, *, index: bool = True) -> None:
    csv = frame.to_csv(index=index)
    st.download_button(label, csv, file_name, "text/csv", icon=":material/download:")


def pick(label: str, options: list, default: str, key: str) -> str:
    """A single choice that is always set and survives page changes."""
    return st.segmented_control(
        label, options, default=default, key=key, required=True, persist_state="session"
    )


def go_to(page: str, **state) -> None:
    """Button callback: open `page` with the given session state."""
    st.session_state.update(page=page, **state)
