"""Charts of out-of-sample results: ranking skill over time and hit rates."""

import pandas as pd
import plotly.graph_objects as go

from ui.charts.common import empty_figure, note
from ui.theme import TOKENS, finish, rgba


def ic_history(by_date: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    title, sub = "Ranking skill over time", "Lines are running means; dots are single test dates."
    columns = ["ic_model", "ic_momentum", "ic_screen"]
    if by_date.empty or by_date[columns].isna().all().all():
        return empty_figure("No test dates yet.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure()
    dots = {"size": 5, "color": rgba(t["muted"], 0.5)}
    fig.add_scatter(
        x=by_date.index,
        y=by_date["ic_model"],
        mode="markers",
        marker=dots,
        name="Model, single date",
        hovertemplate="%{y:.3f}",
    )
    for column, colour in zip(columns, t["series"], strict=False):
        mean = by_date[column].expanding().mean()
        name = column.removeprefix("ic_").capitalize()
        line = {"color": colour, "width": 2.4 if column == "ic_model" else 1.6}
        fig.add_scatter(x=by_date.index, y=mean, name=name, line=line, hovertemplate="%{y:.3f}")
    fig.add_hline(y=0, line={"color": t["axis"], "width": 1.5}, layer="below")
    fig.update_yaxes(title="rank correlation (IC)", tickformat=".2f")
    fig.update_xaxes(hoverformat="%d %b %Y")
    fig.update_layout(margin={"l": 72, "r": 24})
    return finish(fig, mode, title, sub, synthetic)


def hit_rates(rates, chance, title, subtitle="", *, mode="light", synthetic=False) -> go.Figure:
    if rates.dropna().empty:
        return empty_figure("No results to compare yet.", mode, title, synthetic, subtitle)
    t = TOKENS[mode]
    colours = [t["accent"] if n == "Model" else rgba(t["muted"], 0.45) for n in rates.index]
    fig = go.Figure(go.Bar(x=rates, y=list(rates.index), orientation="h", textposition="outside"))
    fig.update_traces(
        marker={"color": colours, "cornerradius": 4},
        cliponaxis=False,
        texttemplate="%{x:.0%}",
        textfont={"size": 13, "color": t["ink"]},
        hovertemplate="%{x:.1%}<extra></extra>",
    )
    top = max(rates.max(), chance) * 1.15 or 1
    fig.update_xaxes(range=[0, top], visible=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    fig.add_vline(x=chance, line={"color": t["muted"], "width": 1.5, "dash": "dash"})
    note(
        fig,
        f"chance {chance:.0%}",
        t["muted"],
        chance,
        0,
        xref="x",
        yanchor="top",
        xanchor="center",
    )
    fig.update_layout(bargap=0.4, hovermode="closest", showlegend=False)
    return finish(fig, mode, title, subtitle, synthetic, height=max(240, 120 + 48 * len(rates)))


def range_shares(
    shares: pd.DataFrame, target: float, title: str, *, mode="light", synthetic=False
) -> go.Figure:
    """How often each model's range held, by group of stocks: a row per group, a dot per model."""
    if shares.dropna(how="all").empty:
        return empty_figure("No results to compare yet.", mode, title, synthetic)
    t = TOKENS[mode]
    rows = list(range(len(shares)))
    fig = go.Figure()
    looks = [(t["muted"], "circle-open"), (t["accent"], "circle")]
    for name, (colour, symbol) in zip(shares.columns, looks, strict=True):
        fig.add_scatter(
            x=shares[name],
            y=rows,
            name=name,
            mode="markers",
            marker={"size": 13, "color": colour, "symbol": symbol, "line_width": 2},
            hovertemplate=f"{name}: %{{x:.1%}}<extra></extra>",
        )
    fig.add_vline(x=target, line={"color": t["ink"], "width": 1.5, "dash": "dash"}, layer="below")
    far = max((shares - target).abs().max().max(), 0.02) * 1.3
    fig.update_xaxes(range=[target - far, target + far], tickformat=".0%", nticks=6)
    fig.update_yaxes(
        tickvals=rows,
        ticktext=[f"{group}  " for group in shares.index],
        range=[len(rows) - 0.5, -0.5],
        showgrid=False,
    )
    fig.update_layout(hovermode="closest", margin={"r": 24, "b": 40})
    subtitle = f"The dashed line is the {target:.0%} the range should hold."
    return finish(fig, mode, title, subtitle, synthetic, height=150 + 48 * len(rows))
