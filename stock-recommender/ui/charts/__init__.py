"""Plotly figure builders. Presentation only: every number arrives already calculated.

Every builder returns a `go.Figure`; empty input gives a figure with one sentence.
"""

from ui.charts.evidence import hit_rates, ic_history
from ui.charts.market import heatmap, lines, scatter, treemap
from ui.charts.price import price
from ui.charts.stock import fingerprint, news_tone, risk_fifths

__all__ = [
    "fingerprint",
    "heatmap",
    "hit_rates",
    "ic_history",
    "lines",
    "news_tone",
    "price",
    "risk_fifths",
    "scatter",
    "treemap",
]
