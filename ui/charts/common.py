"""Pieces shared by the chart modules."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui.theme import TOKENS, finish


def empty_figure(
    message: str, mode: str, title: str, synthetic: bool, subtitle: str = ""
) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_annotations(font={"size": 14, "color": TOKENS[mode]["muted"]})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return finish(fig, mode, title, subtitle, synthetic, height=260)


def note(fig, text: str, colour: str, x, y, **kwargs) -> None:
    """A 12px annotation without an arrow, placed in paper coordinates unless told otherwise."""
    where = {"xref": "paper", "yref": "paper", "xanchor": "left", "yanchor": "bottom"} | kwargs
    fig.add_annotation(text=text, x=x, y=y, showarrow=False, font_color=colour, **where)


def ink(fill: str) -> str:
    """Black or white, whichever has the higher WCAG contrast on `fill`."""
    parts = [int(fill[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
    light = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "#000000" if (light + 0.05) / 0.05 >= 1.05 / (light + 0.05) else "#ffffff"


def mix(start: str, end: str, share: float) -> str:
    pairs = [(int(start[i : i + 2], 16), int(end[i : i + 2], 16)) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a + (b - a) * share):02x}" for a, b in pairs)


def diverging(t: dict) -> list:
    return [[0, t["down"]], [0.5, t["mid"]], [1, t["up"]]]


def swarm_offsets(values: pd.Series) -> np.ndarray:
    """Vertical offsets that stop dots with similar values from hiding each other."""
    spread = values.max() - values.min()
    cell = np.floor((values - values.min()) / (spread or 1.0) * 60)
    place = values.groupby(cell).cumcount().to_numpy()
    steps = (place + 1) // 2 * np.where(place % 2, 1, -1)
    return 0.38 * steps / max(np.abs(steps).max(), 8)
