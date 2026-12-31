"""The view object each page renders, and the table of today's recommendations."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from app_pages import loading
from stockrec import synthetic
from ui.flags import FROTH, active_warnings, warning_labels

# Price windows: a number of trading days, or a first date.
SPANS = {
    "3M": 63,
    "6M": 126,
    "1Y": 252,
    "2Y": 504,
    "2023 on": "2023-01-01",
    "All": loading.HISTORY_FROM,
}
FEATURE_COLUMNS = ["ret_63", "vol_63", "mom_12_1", "dollar_vol_21", "dist_sma_200"]


@dataclass(frozen=True)
class View:
    """What one run of the app shows."""

    data: loading.Dataset  # everything loaded for the chosen source
    watch: list[str]  # the session's watchlist
    ai_group: list[str]  # names compared as the "AI group"; may be empty
    table: pd.DataFrame  # today's recommendations plus the columns the pages show
    headlines: pd.DataFrame | None  # invented for the demo, else those fetched this session
    mode: str  # key of ui.theme.TOKENS, for the charts
    explain: bool = True  # whether to show the introductions
    run_id: int | None = None  # this run in the screening database; None if it is not saved

    @property
    def prices_only(self) -> list[str]:
        """Watchlist names that have prices but are not in the universe, so no model results."""
        return [t for t in self.watch if t in self.data.all_close and t not in self.table.index]


def cut_to_span(frame: pd.DataFrame, span: str) -> pd.DataFrame:
    """The rows of a date-indexed frame that fall in the named window."""
    since = SPANS[span]
    if isinstance(since, str):
        return frame[frame.index >= since]
    return frame.tail(since)


def _headlines(data: loading.Dataset) -> pd.DataFrame | None:
    if data.synthetic:
        return synthetic.make_headlines(data.stocks, data.analysis.asof)
    fetched = list(st.session_state.get("news", {}).values())
    return pd.concat(fetched, ignore_index=True) if fetched else None


def _today_table(
    data: loading.Dataset,
    watch: list[str],
    ai_group: list[str],
    headlines: pd.DataFrame | None,
) -> pd.DataFrame:
    """Recommendations for this watchlist plus features, group, frothiness and warning text."""
    table = loading.ranked(data.source, data.tickers, tuple(watch), headlines).copy()
    table = table.join(data.analysis.features[FEATURE_COLUMNS])
    table["frothy"] = table["dist_sma_200"] >= FROTH
    others = "Rest" if ai_group else "All"
    table["group"] = np.where(table.index.isin(ai_group), "AI group", others)
    table["warnings"] = [warning_labels(active_warnings(row)) for _, row in table.iterrows()]
    return table


def build_view(data: loading.Dataset, watch: list[str], ai_group: list[str], mode: str) -> View:
    headlines = _headlines(data)
    table = _today_table(data, watch, ai_group, headlines)
    return View(
        data=data,
        watch=watch,
        ai_group=ai_group,
        table=table,
        headlines=headlines,
        mode=mode,
    )
