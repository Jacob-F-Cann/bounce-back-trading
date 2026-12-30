"""Screener page: verdict banner, filters, scatter plot and the ranked table."""

import numpy as np
import pandas as pd
import streamlit as st

from app_pages import saving
from app_pages.view import View
from ui import charts
from ui.components import chart, download, go_to, pick, table_of
from ui.flags import FROTH_NOTE

TABLE_COLUMNS = [
    "rank",
    "group",
    "final_score",
    "jump_prob",
    "risk_prob",
    "ret_63",
    "vol_63",
    "mom_12_1",
    "warnings",
    "similar_to",
    "reasons",
]


def render(view: View) -> None:
    _verdict_banner(view)
    matching = _filtered(view)
    st.markdown(f"**{len(matching)} of {len(view.table)} names** match.")
    if matching.empty:
        st.info("No names match. Loosen a filter.")
        return
    if len(matching) < len(view.table):
        saving.save_filter(view, _filter_settings(view.data.source), list(matching.index))
    selected = _scatter_selection(view, matching)
    if len(selected) < len(matching):
        saving.save_selection(view, sorted(selected.index), "screener chart")
    _ranked_table(view, selected)


def _verdict_banner(view: View) -> None:
    ranker = "screen only (unproven)"
    if "model" in set(view.table["signal_source"]):
        ranker = "model"
    with st.container(horizontal=True, key="card_verdict", vertical_alignment="center"):
        if ranker == "model":
            st.badge("EDGE DETECTED (historical)", color="blue", icon=":material/science:")
        else:
            st.badge("NO TRUSTED EDGE", color="orange", icon=":material/science:")
        st.markdown(
            f"Ranking uses the {ranker}. A high rank means strong past returns, low volatility and "
            "a price near its high. It has not been shown to predict anything."
            if ranker != "model"
            else "Ranking uses the model."
        )


def _filtered(view: View) -> pd.DataFrame:
    """Draw the filter card and return the rows that pass it."""
    table, source = view.table, view.data.source
    with st.container(key="card_filters"):
        group_box, volatility_box, momentum_box, volume_box = st.columns(4, gap="medium")
        groups = ["All", "AI group", "Rest"] if view.ai_group else ["All"]
        with group_box:
            group = pick("Group", groups, "All", f"group_{source}")
        keep = _max_filter(
            volatility_box, "Max volatility %", table["vol_63"] * 100, f"vol_63_{source}"
        )
        keep &= _range_filter(
            momentum_box, "Past-year return %", table["mom_12_1"] * 100, f"mom_12_1_{source}"
        )
        keep &= _min_filter(
            volume_box,
            "Min daily volume $M",
            table["dollar_vol_21"] * 1e-6,
            f"dollar_vol_21_{source}",
        )
        with st.container(horizontal=True, gap="medium"):
            calm = st.toggle("Hide names with warnings", key="calm", persist_state="session")
            passed = st.toggle("Passed screen only", key="passed", persist_state="session")
            frothy = st.toggle(
                "Frothy only", key="frothy", help=FROTH_NOTE, persist_state="session"
            )
    if group != "All":
        keep &= table["group"] == group
    if calm:
        keep &= table["warnings"] == ""
    if passed:
        keep &= table["passed"]
    if frothy:
        keep &= table["frothy"]
        st.caption(FROTH_NOTE)
    return table[keep]


def _filter_settings(source: str) -> dict:
    """What the filters are set to. A slider at its limit hides nothing."""
    widgets = {
        "group": f"group_{source}",
        "max_volatility_pct": f"vol_63_{source}",
        "past_year_return_pct": f"mom_12_1_{source}",
        "min_daily_volume_musd": f"dollar_vol_21_{source}",
        "hide_warnings": "calm",
        "passed_screen_only": "passed",
        "frothy_only": "frothy",
    }
    return {name: st.session_state[key] for name, key in widgets.items()}


def _slider_limits(values: pd.Series) -> tuple[float, float]:
    """Whole-number limits around the finite values, at least one apart."""
    finite = values[np.isfinite(values)]
    low, high = 0.0, 1.0
    if len(finite):
        low, high = np.floor(finite.min()), np.ceil(finite.max())
    return float(low), float(max(high, low + 1))


def _slider(box, label: str, limits: tuple[float, float], start, key: str):
    low, high = limits
    return box.slider(label, low, high, start, format="%.0f", key=key, persist_state="session")


def _within(values: pd.Series, limits, chosen_low: float, chosen_high: float) -> pd.Series:
    """Rows inside the chosen bounds. A bound left at its limit keeps names with no value yet."""
    low, high = limits
    keep = pd.Series(True, index=values.index)
    if chosen_low > low:
        keep &= values >= chosen_low
    if chosen_high < high:
        keep &= values <= chosen_high
    return keep


def _max_filter(box, label: str, values: pd.Series, key: str) -> pd.Series:
    limits = _slider_limits(values)
    low, high = limits
    maximum = _slider(box, label, limits, high, key)
    return _within(values, limits, low, maximum)


def _min_filter(box, label: str, values: pd.Series, key: str) -> pd.Series:
    limits = _slider_limits(values)
    low, high = limits
    minimum = _slider(box, label, limits, low, key)
    return _within(values, limits, minimum, high)


def _range_filter(box, label: str, values: pd.Series, key: str) -> pd.Series:
    limits = _slider_limits(values)
    minimum, maximum = _slider(box, label, limits, limits, key)
    return _within(values, limits, minimum, maximum)


def _scatter_selection(view: View, shown: pd.DataFrame) -> pd.DataFrame:
    """Draw the scatter plot; return the points selected on it, or every row if none are."""
    # A new key gives a new chart, which is how the selection is cleared.
    turn = st.session_state.get("turn", 0)
    fig = charts.scatter(shown, mode=view.mode, synthetic=view.data.synthetic)
    event = chart(
        fig,
        f"scatter_{turn}",
        "Past-year return against volatility for every stock shown",
        on_select="rerun",
        selection_mode=("points", "box"),
    )
    picked = [point["customdata"][0] for point in event.selection.points] if event else []
    if not picked:
        return shown
    selected = shown[shown.index.isin(picked)]
    st.button(
        f"Clear selection ({len(selected)})",
        icon=":material/close:",
        on_click=st.session_state.update,
        kwargs={"turn": turn + 1},
    )
    return selected


def _ranked_table(view: View, shown: pd.DataFrame) -> None:
    present = [column for column in TABLE_COLUMNS if column in shown]
    if not view.data.analysis.risk.reliable:  # there is no chance to show for any stock
        present.remove("risk_prob")
    out = shown[present].rename_axis("ticker").reset_index()
    tickers = list(out["ticker"])

    def open_selected_row():
        if rows := st.session_state["rows"].selection.rows:
            go_to("Stock", ticker=tickers[rows[0]])

    table_of(
        out,
        hide_index=True,
        height=min(560, 38 + 35 * len(out)),
        key="rows",
        on_select=open_selected_row,
        selection_mode="single-row",
    )
    st.caption("Select a row to open the stock.")
    export = out.assign(data_source=view.data.source)
    download("Download CSV", export, "screener.csv", index=False)
