"""What each watchlist name depends on."""

import pandas as pd
import plotly.graph_objects as go

from ui.charts.common import diverging, empty_figure, ink, mix
from ui.theme import TOKENS, finish

LIMIT = 0.05  # moves beyond this have the strongest colour
HOVER = (
    "<b>%{y}</b> and %{x}<br>%{customdata[0]:+.1%} in a usual week<br>"
    "%{customdata[1]:+.2f}% for each 1% (%{customdata[2]:+.2f} to %{customdata[3]:+.2f})"
    "<extra></extra>"
)


def dependence(table: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    """`table`: the rows of exposure.sensitivities, in the order to draw the names."""
    title = "What each name moved with"
    sub = "Move that came with a usual weekly rise."
    if table["usual_week"].isna().all():
        return empty_figure("No name has a year of prices.", mode, title, synthetic)
    t = TOKENS[mode]
    clear = table[table["clear"]]
    shades = (clear["usual_week"] / LIMIT).clip(-1, 1)
    fills = [mix(t["mid"], t["up" if share > 0 else "down"], abs(share)) for share in shades]
    details = ["usual_week", "per_point", "low", "high"]
    fig = go.Figure()
    # Every pair can be hovered, including the blank ones.
    fig.add_heatmap(
        x=table["yardstick"],
        y=table["ticker"],
        z=table["usual_week"].where(table["clear"]),
        customdata=table[details].to_numpy(),
        colorscale=diverging(t),
        zmin=-LIMIT,
        zmax=LIMIT,
        xgap=2,
        ygap=2,
        hoverongaps=True,
        hovertemplate=HOVER,
        showscale=False,
    )
    fig.add_scatter(
        x=clear["yardstick"],
        y=clear["ticker"],
        text=[f"{move:+.1%}" for move in clear["usual_week"]],
        textfont={"size": 12, "color": [ink(fill) for fill in fills]},
        mode="text",
        hoverinfo="skip",
        showlegend=False,
    )
    names = list(dict.fromkeys(table["ticker"]))
    fig.update_xaxes(side="top", tickangle=0, type="category", showgrid=False, showspikes=False)
    fig.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=names[::-1],
        range=[-0.5, len(names) - 0.5],
        dtick=1,
        showgrid=False,
        ticksuffix="  ",
    )
    fig.update_layout(hovermode="closest", margin={"t": 96, "b": 16, "r": 16})
    return finish(fig, mode, title, sub, synthetic, height=120 + 24 * len(names))
