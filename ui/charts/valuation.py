"""Valuation charts: value by scenario, by growth, and by cost of equity and later growth."""

import pandas as pd
import plotly.graph_objects as go

from ui.charts.common import diverging, empty_figure, ink, mix, note
from ui.theme import TOKENS, finish

COLOUR_LIMIT = 0.5  # the grid's colours stop at 50% above or below the price
SHOWN_ABOVE_PRICE = 2.5  # the growth chart stops at this many times the price


def _dollars(value: float) -> str:
    return f"${value:,.2f}" if value >= 0 else f"-${-value:,.2f}"


def scenario_values(values: pd.Series, price: float, *, mode="light", synthetic=False):
    """`values`: value of a share, indexed by scenario name."""
    title, sub = "Value of a share in each scenario", "The line marks the last price."
    values = values.dropna()
    if values.empty:
        return empty_figure("No scenario has a value.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=list(values.index),
            orientation="h",
            marker={"color": t["accent"], "cornerradius": 4},
            text=[_dollars(value) for value in values],
            textposition="outside",
            textfont={"size": 13, "color": t["ink"]},
            cliponaxis=False,
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    fig.add_vline(x=price, line={"color": t["ink"], "width": 2, "dash": "dot"})
    # Above the bars, where no label can cover it.
    note(fig, f"price {_dollars(price)}", t["ink"], price, 1, xref="x", xanchor="center")
    low, high = min(values.min(), 0), max(values.max(), price)
    room = 0.2 * (high - low)
    fig.update_xaxes(
        range=[low - room if low < 0 else 0, high + room], tickprefix="$", showspikes=False
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    fig.update_layout(bargap=0.45, hovermode="closest", showlegend=False)
    return finish(fig, mode, title, sub, synthetic, height=380)


def value_by_growth(
    curve: pd.Series, price: float, implied: list[float], *, mode="light", synthetic=False
):
    """`curve`: value of a share, indexed by yearly sales growth in years 1 to 10."""
    title = "What growth would justify the price?"
    sub = "Value of a share if sales grow at one steady rate for ten years."
    curve = curve.dropna()
    if curve.empty:
        return empty_figure("No value for these assumptions.", mode, title, synthetic, sub)
    t = TOKENS[mode]
    fig = go.Figure(
        go.Scatter(
            x=curve.index,
            y=curve,
            mode="lines",
            line={"color": t["accent"], "width": 2.2},
            hovertemplate="%{x:.0%} growth: $%{y:,.2f}<extra></extra>",
        )
    )
    fig.add_hline(y=price, line={"color": t["ink"], "width": 2, "dash": "dot"})
    note(fig, f"price {_dollars(price)}", t["ink"], 0.01, price, yref="y")
    marker = {"color": t["accent"], "size": 11, "line": {"width": 2, "color": t["surface"]}}
    fig.add_scatter(
        x=implied,
        y=[price] * len(implied),
        mode="markers+text",
        marker=marker,
        text=[f"<b>{growth:.1%}</b>" for growth in implied],
        textposition="bottom right",
        textfont={"size": 13, "color": t["ink"]},
        hoverinfo="skip",
    )
    top = SHOWN_ABOVE_PRICE * price
    shown = curve[curve <= top]
    right = shown.index[-1] if len(shown) else curve.index[-1]
    fig.update_xaxes(range=[curve.index[0], right], tickformat=".0%", title="sales growth a year")
    fig.update_yaxes(range=[min(curve.min(), 0), top], tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(ticklabelstandoff=6)
    fig.update_layout(hovermode="closest", showlegend=False, margin={"r": 24, "b": 62})
    return finish(fig, mode, title, sub, synthetic, height=380)


def value_grid(grid: pd.DataFrame, price: float, *, mode="light", synthetic=False):
    """`grid`: value of a share by cost of equity (rows) and growth after year 10 (columns)."""
    title = "How much two assumptions matter"
    sub = "Value of a share. Blue is above the last price, orange below."
    if grid.empty or grid.isna().all().all():
        return empty_figure("No value for these assumptions.", mode, title, synthetic, sub)
    t = TOKENS[mode]
    gap = grid / price - 1
    text = [[("" if pd.isna(v) else _dollars(v)) for v in row] for row in grid.to_numpy()]
    fig = go.Figure(
        go.Heatmap(
            z=gap,
            x=[f"{growth:.1%}" for growth in grid.columns],
            y=[f"{cost:.1%}" for cost in grid.index],
            colorscale=diverging(t),
            zmin=-COLOUR_LIMIT,
            zmax=COLOUR_LIMIT,
            xgap=2,
            ygap=2,
            text=text,
            showscale=False,
            hovertemplate="Cost of equity %{y}, later growth %{x}<br>%{text}, "
            "%{z:+.0%} from the price<extra></extra>",
        )
    )
    # Annotations, because a heatmap's own labels cannot each take a readable colour.
    for i, row in enumerate(text):
        for j, label in enumerate(row):
            share = 0.0 if not label else max(-1.0, min(1.0, gap.iat[i, j] / COLOUR_LIMIT))
            fill = mix(t["mid"], t["up" if share > 0 else "down"], abs(share))
            font = {"size": 13, "color": ink(fill)}
            fig.add_annotation(x=j, y=i, text=label, showarrow=False, font=font)
    fig.update_xaxes(title="growth after year 10", showspikes=False, type="category")
    fig.update_yaxes(title="cost of equity", autorange="reversed", showgrid=False, type="category")
    fig.update_layout(hovermode="closest", margin={"l": 72, "r": 24, "b": 56})
    return finish(fig, mode, title, sub, synthetic, height=380)
