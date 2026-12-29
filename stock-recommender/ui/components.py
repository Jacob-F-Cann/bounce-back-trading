"""Streamlit pieces that more than one page uses."""

from typing import NamedTuple

import pandas as pd
import streamlit as st

from ui import theme
from ui.flags import FROTH_NOTE, FROTH_TAG, WARNINGS, active_warnings


def _share_bar(label: str):
    return st.column_config.ProgressColumn(label, min_value=0, max_value=1, format="%.2f")


COLUMNS = {
    "rank": st.column_config.NumberColumn("Rank", width="small"),
    "ticker": st.column_config.TextColumn("Ticker", pinned=True),
    "group": "Group",
    "final_score": _share_bar("Score"),
    "correlation": _share_bar("Correlation"),
    "ret_63": st.column_config.NumberColumn("3M return", format="percent"),
    "vol_63": st.column_config.NumberColumn("Volatility", format="percent"),
    "mom_12_1": st.column_config.NumberColumn("12-1M momentum", format="percent"),
    "warnings": st.column_config.TextColumn("Warnings", width="medium"),
    "similar_to": "Moves like",
    "reasons": st.column_config.TextColumn("Reasons", width="large"),
    "published": st.column_config.DateColumn("Date", format="D MMM", width="small"),
    "title": st.column_config.TextColumn("Headline", width="large"),
    "score": st.column_config.NumberColumn("Tone", format="%+.2f", width="small"),
    "url": st.column_config.LinkColumn("Link", display_text="open", width="small"),
}


class Figure(NamedTuple):
    """One headline number."""

    label: str
    value: str
    help: str | None = None


def figures(*items: Figure) -> None:
    """A row of headline numbers."""
    with st.container(horizontal=True, key="figures"):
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
            st.dataframe(values, width=560, column_config=COLUMNS)
    return event


def table_of(frame: pd.DataFrame, **options):
    """st.dataframe with the app's column names and formats."""
    return st.dataframe(frame, column_config=COLUMNS, **options)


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
