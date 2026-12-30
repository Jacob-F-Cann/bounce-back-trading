"""Market-wide and comparison charts: treemap, scatter, correlation heatmap and line series."""

import html
from typing import NamedTuple

import pandas as pd
import plotly.graph_objects as go

from ui.charts.common import diverging, empty_figure, ink, mix, note
from ui.theme import TOKENS, finish


class TreeNode(NamedTuple):
    id: str
    label: str
    parent: str
    size: float
    colour: str
    value: str = ""  # the return as text
    warnings: str = ""


def _tree_nodes(data: pd.DataFrame, limit: float, t: dict) -> list[TreeNode]:
    """The root, one node per group and one per stock, coloured by return up to +/-`limit`."""
    nodes = [TreeNode("all", "All stocks", "", 0.0, t["raised"])]
    for group in data["group"].unique():
        nodes.append(TreeNode(f"g/{group}", group, "all", 0.0, t["raised"]))
    for ticker, row in data.iterrows():
        share = 0.0 if pd.isna(row["ret"]) else max(-1.0, min(1.0, row["ret"] / limit))
        colour = mix(t["mid"], t["up" if share > 0 else "down"], abs(share))
        value = "no data" if pd.isna(row["ret"]) else f"{row['ret']:+.1%}"
        warnings = html.escape(str(row["warnings"] or ""))
        parent = f"g/{row['group']}"
        nodes.append(TreeNode(ticker, ticker, parent, row["size"], colour, value, warnings))
    return nodes


def _add_colour_scale(fig: go.Figure, limit: float, t: dict) -> None:
    """A treemap has no colour bar of its own, so an empty scatter carries one."""
    colorbar = {
        "tickformat": "+.0%",
        "thickness": 10,
        "len": 0.8,
        "outlinewidth": 0,
        "x": 1.01,
    }
    marker = {
        "colorscale": diverging(t),
        "cmin": -limit,
        "cmax": limit,
        "color": [0],
        "showscale": True,
        "colorbar": colorbar,
    }
    fig.add_scatter(x=[None], y=[None], marker=marker, showlegend=False)


def treemap(table: pd.DataFrame, window: str, *, mode="light", synthetic=False) -> go.Figure:
    title, sub = f"Market map: {window} return", "Area shows size. Click a group to zoom in."
    data = table[table["size"] > 0] if len(table) else table
    if data.empty or data["ret"].isna().all():
        return empty_figure("No returns to map yet.", mode, title, synthetic)
    t = TOKENS[mode]
    limit = max(data["ret"].abs().quantile(0.9), 0.01)
    nodes = _tree_nodes(data, limit, t)
    fig = go.Figure(
        go.Treemap(
            ids=[n.id for n in nodes],
            labels=[n.label for n in nodes],
            parents=[n.parent for n in nodes],
            values=[n.size for n in nodes],
            customdata=[(n.value, n.warnings) for n in nodes],
            branchvalues="remainder",
            texttemplate="<b>%{label}</b><br>%{customdata[0]}",
            hovertemplate="<b>%{label}</b> %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
            textfont={"color": [ink(n.colour) for n in nodes], "size": 13},
            textposition="middle center",
            marker={
                "colors": [n.colour for n in nodes],
                "cornerradius": 4,
                "line": {"width": 1.5},
            },
            tiling={"pad": 0},
            pathbar={"visible": True, "thickness": 22, "textfont": {"size": 12}},
        )
    )
    fig.update_traces(marker_line_color=t["surface"], marker_pad={"t": 24, "l": 3, "r": 3, "b": 3})
    _add_colour_scale(fig, limit, t)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(uniformtext={"minsize": 12, "mode": "hide"}, hovermode="closest")
    fig.update_layout(margin={"l": 8, "r": 64, "b": 8})
    return finish(fig, mode, title, sub, synthetic, height=560)


def _add_stock_markers(fig: go.Figure, data: pd.DataFrame, t: dict) -> None:
    """One trace per kind of stock; area is dollar volume, and the watchlist is labelled."""
    volume = data["dollar_vol_21"].fillna(0)
    size_ref = 2 * max(volume.max(), 1) / 34**2  # the busiest name is 34px wide
    warned = data["warnings"].fillna("") != ""
    ai = data["group"] == "AI group"
    for name, pick, colour, symbol in (
        ("Rest", ~ai & ~warned, t["muted"], "circle"),
        ("AI group", ai & ~warned, t["accent"], "circle"),
        ("Warned", warned, t["warn_mark"], "diamond"),
    ):
        part = data[pick]
        if part.empty:
            continue
        marker = {
            "color": colour,
            "symbol": symbol,
            "size": volume[pick],
            "sizemode": "area",
            "sizeref": size_ref,
            "sizemin": 4,
            "opacity": 0.8,
            "line": {"width": 2, "color": t["surface"]},
        }
        labels = [
            ticker if watched else ""
            for ticker, watched in zip(part.index, part["in_watchlist"], strict=True)
        ]
        warnings = [html.escape(str(w)) for w in part["warnings"].fillna("")]
        fig.add_scatter(
            x=part["vol_63"],
            y=part["mom_12_1"],
            name=name,
            mode="markers+text",
            marker=marker,
            text=labels,
            textposition="top center",
            textfont={"size": 12, "color": t["ink"]},
            customdata=list(zip(part.index, warnings, strict=True)),
            hovertemplate="<b>%{customdata[0]}</b><br>Volatility %{x:.0%}<br>"
            "Past-year return %{y:+.0%}<br>%{customdata[1]}<extra></extra>",
        )


def _add_median_rules(fig: go.Figure, data: pd.DataFrame, t: dict) -> None:
    volatility, momentum = data["vol_63"].median(), data["mom_12_1"].median()
    rule = {"color": t["axis"], "width": 1}
    fig.add_vline(x=volatility, line=rule)
    fig.add_hline(y=momentum, line=rule)
    note(fig, "median volatility", t["muted"], volatility, 0, xref="x", xshift=4)
    note(fig, "median return", t["muted"], 1, momentum, yref="y", xanchor="right")


def scatter(table: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    title = "Past-year return against volatility"
    sub = "Marker area shows daily dollar volume. Lines mark the medians."
    data = table.dropna(subset=["vol_63", "mom_12_1"]) if len(table) else table
    if data.empty:
        return empty_figure("Not enough history to place any stock.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure()
    _add_stock_markers(fig, data, t)
    _add_median_rules(fig, data, t)
    fig.update_xaxes(title="3-month volatility, annualised", tickformat=".0%", showspikes=False)
    fig.update_yaxes(title="past-year return, skipping the last month", tickformat="+.0%")
    fig.update_layout(hovermode="closest", legend={"itemsizing": "constant"})
    fig.update_layout(margin={"l": 72, "r": 24, "b": 56})
    return finish(fig, mode, title, sub, synthetic, height=540)


def heatmap(corr: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    title = "Which names move together"
    sub = "Correlation of daily returns after removing the market, about 6 months."
    if len(corr) > 24:
        raise ValueError("heatmap() takes at most 24 names")
    if corr.empty or corr.isna().all().all():
        return empty_figure("Not enough shared history to compare.", mode, title, synthetic)
    t = TOKENS[mode]
    colorbar = {
        "orientation": "h",
        "len": 0.4,
        "x": 0.5,
        "y": 0,
        "yref": "container",
        "yanchor": "bottom",
        "thickness": 10,
        "outlinewidth": 0,
        "tickformat": ".1f",
    }
    fig = go.Figure(
        go.Heatmap(
            z=corr.to_numpy(),
            x=list(corr.columns),
            y=list(corr.index),
            colorscale=diverging(t),
            zmin=-1,
            zmax=1,
            xgap=2,
            ygap=2,
            texttemplate="%{z:.2f}" if len(corr) <= 10 else None,
            textfont={"size": 12},
            hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>",
            colorbar=colorbar,
        )
    )
    fig.update_xaxes(constrain="domain", showspikes=False, tickangle=-90, automargin=True)
    fig.update_yaxes(autorange="reversed", scaleanchor="x", constrain="domain", showgrid=False)
    fig.update_layout(hovermode="closest", margin={"r": 24, "b": 120})
    return finish(fig, mode, title, sub, synthetic, height=max(420, 210 + 28 * len(corr)))


class LineStyle(NamedTuple):
    name: str
    colour: str
    dash: str
    width: float


class LineEnd(NamedTuple):
    name: str
    date: pd.Timestamp
    value: float


def _series_styles(names, benchmark, table, t) -> list[LineStyle]:
    """Series colours in order (the fourth is dashed), then the benchmark as a thin grey line."""
    styles = [
        LineStyle(name, t["series"][i], "dash" if i == 3 else "solid", 2.2)
        for i, name in enumerate(names)
    ]
    if benchmark in table:
        styles.append(LineStyle(benchmark, t["muted"], "solid", 1.4))
    return styles


def _add_series(fig, table, styles, percent, t) -> list[LineEnd]:
    """Draw each line with a dot on its last value; return where the lines end."""
    ends = []
    hover = "%{y:.1%}" if percent else "%{y:,.1f}"
    for name, colour, dash, width in styles:
        line = {"color": colour, "dash": dash, "width": width}
        fig.add_scatter(x=table.index, y=table[name], name=name, line=line, hovertemplate=hover)
        valid = table[name].dropna()
        if len(valid):
            end = LineEnd(name, valid.index[-1], valid.iloc[-1])
            ends.append(end)
            dot = {"color": colour, "size": 8, "line": {"width": 2, "color": t["surface"]}}
            fig.add_scatter(
                x=[end.date],
                y=[end.value],
                marker=dot,
                mode="markers",
                showlegend=False,
                hoverinfo="skip",
            )
    return ends


def _label_line_ends(fig, table, ends: list[LineEnd], t) -> None:
    """Name a line at its end only where no other line ends close by."""
    gap = 0.05 * (table.max().max() - table.min().min())
    for end in ends:
        if all(abs(end.value - other.value) >= gap for other in ends if other.name != end.name):
            note(
                fig,
                str(end.name),
                t["ink"],
                end.date,
                end.value,
                xref="x",
                yref="y",
                yanchor="middle",
                xshift=8,
            )


def lines(table, title, subtitle, benchmark=None, percent=False, *, mode="light", synthetic=False):
    names = [c for c in table.columns if c != benchmark]
    if len(names) > 4:
        raise ValueError("lines() draws at most 4 series plus a benchmark")
    if table.empty or table.isna().all().all():
        return empty_figure("No data for this period.", mode, title, synthetic, subtitle)
    t = TOKENS[mode]
    fig = go.Figure()
    ends = _add_series(fig, table, _series_styles(names, benchmark, table, t), percent, t)
    _label_line_ends(fig, table, ends, t)
    fig.update_yaxes(tickformat=".0%" if percent else ",.0f")
    fig.update_xaxes(hoverformat="%d %b %Y")
    fig.update_layout(margin_r=max(72, 8 * max(len(str(end.name)) for end in ends) + 20))
    return finish(fig, mode, title, subtitle, synthetic)


def daily_moves(moves: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    """`moves`: columns change and times_usual, in the order to draw them from the top."""
    title = "Biggest moves for their size"
    sub = "The day's move divided by each name's usual daily move. Labels show the move itself."
    data = moves.dropna(subset=["change", "times_usual"])
    if data.empty:
        return empty_figure("No moves to show.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure(
        go.Bar(
            x=data["times_usual"],
            y=list(data.index),
            orientation="h",
            marker={"color": [t["up"] if x >= 0 else t["down"] for x in data["times_usual"]]},
            text=[f"{change:+.1%}" for change in data["change"]],
            textposition="outside",
            textfont={"size": 12, "color": t["ink"]},
            cliponaxis=False,
            hovertemplate="%{y}: %{text}, %{x:.1f} times usual<extra></extra>",
        )
    )
    fig.add_vline(x=0, line={"color": t["axis"], "width": 1})
    limit = 1.25 * max(data["times_usual"].abs().max(), 1.0)
    fig.update_xaxes(range=[-limit, limit], ticksuffix="x", showspikes=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ", type="category")
    fig.update_layout(bargap=0.35, hovermode="closest", showlegend=False)
    return finish(fig, mode, title, sub, synthetic, height=140 + 28 * len(data))
