"""Plotly figure builders. Presentation only: every number arrives already calculated.

Every builder returns a `go.Figure`; empty input gives a figure with one sentence.
"""

from ui.charts.approaches import input_gains, learned_curve, learned_map, learned_maps, search_tries
from ui.charts.evidence import hit_rates, ic_history, range_shares
from ui.charts.exposure import dependence
from ui.charts.market import daily_moves, heatmap, lines, scatter, treemap
from ui.charts.models import (
    FLAGGED_SHARE,
    calibration,
    precision_recall,
    roc,
    shap_beeswarm,
    shap_scatter,
    shap_waterfall,
)
from ui.charts.price import price
from ui.charts.stock import earnings_moves, fingerprint, news_tone, risk_fifths
from ui.charts.valuation import scenario_values, value_by_growth, value_grid

__all__ = [
    "FLAGGED_SHARE",
    "calibration",
    "daily_moves",
    "dependence",
    "earnings_moves",
    "fingerprint",
    "heatmap",
    "hit_rates",
    "ic_history",
    "input_gains",
    "learned_curve",
    "learned_map",
    "learned_maps",
    "lines",
    "news_tone",
    "precision_recall",
    "price",
    "range_shares",
    "risk_fifths",
    "roc",
    "scatter",
    "scenario_values",
    "search_tries",
    "shap_beeswarm",
    "shap_scatter",
    "shap_waterfall",
    "treemap",
    "value_by_growth",
    "value_grid",
]
