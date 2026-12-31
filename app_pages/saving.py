"""Saves real-price runs and the viewer's choices to one SQLite file."""

import sqlite3
from collections.abc import Callable

import pandas as pd
import streamlit as st

from app_pages import loading
from app_pages.view import View
from stockrec import database, modelling_tables, screening_tables
from ui.flags import FROTH

DATABASE = loading.ROOT / "data" / "bounce_back.db"
PROBLEMS = (sqlite3.Error, OSError, ValueError)


def save_run(view: View) -> int | None:
    """Save today's data and results. Return the screening run's id, or None if not saved."""
    if view.data.synthetic or not loading.on_own_computer():
        return None
    if not DATABASE.exists():
        _save_run.clear()  # the file was moved or deleted, so its run ids are gone
    try:
        shown = database.frame_hash(view.table)
        run_id = _save_run(shown, tuple(view.watch), tuple(view.ai_group), view)
    except PROBLEMS as exc:
        st.warning(f"This run was not saved: {exc}")
        return None
    st.sidebar.caption("Saved to data/bounce_back.db.")
    return run_id


@st.cache_data(ttl=loading.KEEP_FOR, show_spinner="Saving the data and results...")
def _save_run(shown: str, watch: tuple[str, ...], ai_group: tuple[str, ...], _view: View) -> int:
    """Save once for each table shown, not on every rerun of the page."""
    data = _view.data
    model_run_id = modelling_tables.save_run(
        DATABASE, data.analysis, data.prices, data.earnings, data.cfg
    )
    return screening_tables.save_screen(
        DATABASE,
        data.analysis,
        _view.table,
        pd.concat([data.prices, data.extra_prices]),
        list(watch),
        list(ai_group),
        FROTH,
        data.cfg,
        model_run_id,
    )


def save_filter(view: View, settings: dict, tickers: list[str]) -> None:
    """Save the Screener's filters and the names that passed them."""
    _save_choice(view, "filter", settings, screening_tables.save_filter, settings, tickers)


def save_comparison(
    view: View, close: pd.DataFrame, falls: pd.DataFrame, corr: pd.DataFrame
) -> None:
    """Save what the Compare page shows."""
    choice = (list(close.columns), close.index[0])
    _save_choice(view, "comparison", choice, screening_tables.save_comparison, close, falls, corr)


def save_selection(view: View, tickers: list[str], how: str) -> None:
    """Save the names opened on the Stock page or picked on the Screener's chart."""
    _save_choice(view, how, tickers, screening_tables.save_selection, tickers, how)


def _save_choice(view: View, kind: str, choice, save: Callable, *details) -> None:
    """Save a choice unless it is the last one of its kind that this session saved."""
    if view.run_id is None:
        return
    key, current = f"saved_{kind}", (view.run_id, choice)
    if st.session_state.get(key) == current:
        return
    try:
        save(DATABASE, view.run_id, *details)
    except PROBLEMS as exc:
        st.warning(f"This choice was not saved: {exc}")
        return
    st.session_state[key] = current
