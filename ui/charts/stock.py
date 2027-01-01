"""Charts about one stock: fingerprint, risk fifth, earnings moves and headline tone."""

import html
import textwrap

import pandas as pd
import plotly.graph_objects as go

from stockrec.config import FEATURE_NAMES
from ui.charts.common import empty_figure, note
from ui.theme import TOKENS, finish, rgba

FIFTH_NOTES = {1: " (calmest)", 5: " (riskiest)"}


def fingerprint(percentiles: pd.Series, *, mode="light", synthetic=False) -> go.Figure:
    title = "How it compares with the other stocks"
    sub = "80 means higher than 80% of them. High is not the same as good."
    values = percentiles.dropna()
    if values.empty:
        return empty_figure("No features for this stock yet.", mode, title, synthetic)
    t = TOKENS[mode]
    names = [FEATURE_NAMES.get(k, str(k)) for k in values.index]
    fig = go.Figure()
    for name in names:
        fig.add_shape(
            type="line",
            x0=0,
            x1=100,
            y0=name,
            y1=name,
            layer="below",
            line={"color": t["raised"], "width": 6},
        )
    dot = {"size": 13, "color": t["accent"], "line": {"width": 2, "color": t["surface"]}}
    hover = "%{y}: %{x:.0f} of 100<extra></extra>"
    fig.add_scatter(x=values, y=names, mode="markers", marker=dot, hovertemplate=hover)
    for name, value in zip(names, values, strict=True):
        note(fig, f"{value:.0f}", t["ink"], 1, name, yref="y", xshift=16, yanchor="middle")
    fig.add_vline(x=50, line={"color": t["muted"], "width": 1}, layer="below")
    fig.update_xaxes(range=[-2, 102], tickvals=[0, 25, 50, 75, 100], showspikes=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    fig.update_layout(hovermode="closest", showlegend=False)
    return finish(fig, mode, title, sub, synthetic, height=max(260, 110 + 30 * len(values)))


def risk_fifths(by_fifth, current, *, mode="light", synthetic=False) -> go.Figure:
    title = "Fell 10% or more within a month"
    sub = "By risk fifth. Past out-of-sample results, all stocks pooled; not this stock's odds."
    if by_fifth.empty or by_fifth["dropped"].isna().all():
        return empty_figure("No out-of-sample results yet.", mode, title, synthetic, sub)
    t = TOKENS[mode]
    here = None if pd.isna(current) else int(current)
    labels = [f"{fifth}{FIFTH_NOTES.get(fifth, '')}" for fifth in by_fifth.index]
    colours = [t["accent"] if i == here else rgba(t["muted"], 0.45) for i in by_fifth.index]
    values = []
    for fifth, share in zip(by_fifth.index, by_fifth["dropped"], strict=True):
        text = "" if pd.isna(share) else f"{share:.0%}"
        values.append(f"<b>{text}<br>this stock</b>" if fifth == here else text)
    fig = go.Figure(go.Bar(x=labels, y=by_fifth["dropped"], text=values, textposition="outside"))
    fig.update_traces(
        marker={"color": colours, "cornerradius": 4},
        cliponaxis=False,
        textfont={"size": 13, "color": t["ink"]},
        hovertemplate="%{y:.1%}",
    )
    fig.update_xaxes(type="category", title="risk fifth", showspikes=False)
    fig.update_yaxes(tickformat=".0%", range=[0, by_fifth["dropped"].max() * 1.18 or 1])
    fig.update_layout(bargap=0.35)
    fig.update_layout(margin={"b": 56, "r": 24})
    return finish(fig, mode, title, sub, synthetic, height=380)


def earnings_moves(reports: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    """`reports`: size, usual and beat by filing date, as earnings_moves.two_day_moves."""
    title = "The last reports"
    sub = "Line: the usual range. Bright bars went past it."
    reports = reports.dropna(subset=["size", "usual"])
    if reports.empty:
        return empty_figure("No reports to show.", mode, title, synthetic, sub)
    t = TOKENS[mode]
    labels = [f"{date:%d %b %Y}" for date in reports.index]
    colours = [t["accent"] if beat else rgba(t["muted"], 0.45) for beat in reports["beat"]]
    fig = go.Figure()
    fig.add_bar(
        x=reports["size"],
        y=labels,
        orientation="h",
        marker={"color": colours, "cornerradius": 4},
        hovertemplate="%{y}: moved %{x:.1%}<extra></extra>",
    )
    fig.add_scatter(
        x=reports["usual"],
        y=labels,
        mode="markers",
        marker={"symbol": "line-ns", "size": 11, "line": {"width": 3, "color": t["ink"]}},
        hovertemplate="%{y}: usual range %{x:.1%}<extra></extra>",
    )
    for label, size in zip(labels, reports["size"], strict=True):
        note(fig, f"{size:.1%}", t["ink"], 1, label, yref="y", xshift=8, yanchor="middle")
    top = reports[["size", "usual"]].max().max()
    fig.update_xaxes(tickformat=".0%", range=[0, top * 1.04 or 1], nticks=5, showspikes=False)
    fig.update_yaxes(type="category", autorange="reversed", showgrid=False, ticksuffix="  ")
    fig.update_layout(bargap=0.35, showlegend=False, hovermode="closest")
    return finish(fig, mode, title, sub, synthetic, height=110 + 32 * len(reports))


def _add_headlines(fig: go.Figure, part: pd.DataFrame, colour: str, t: dict) -> None:
    """A stem from zero and a dot for each headline; the title shows on hover."""
    stem_x = [x for date in part["published"] for x in (date, date, None)]
    stem_y = [y for score in part["score"] for y in (0, score, None)]
    line = {"color": colour, "width": 2}
    fig.add_scatter(x=stem_x, y=stem_y, mode="lines", line=line, showlegend=False, hoverinfo="skip")
    notes = []
    for title in part["title"]:  # untrusted text: escape
        wrapped = textwrap.wrap(str(title), 60)
        notes.append("<br>".join(html.escape(row, quote=False) for row in wrapped))
    dot = {"color": colour, "size": 10, "line": {"width": 2, "color": t["surface"]}}
    fig.add_scatter(
        x=part["published"],
        y=part["score"],
        mode="markers",
        marker=dot,
        hovertext=notes,
        hovertemplate="%{hovertext}<br>%{x|%d %b}<extra></extra>",
        showlegend=False,
    )


def news_tone(headlines: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    title, sub = "Headline tone", "Tone of wording, not a price signal."
    data = headlines.dropna(subset=["score"]) if len(headlines) else headlines
    if data.empty:
        return empty_figure("No scored headlines.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure()
    for colour, part in (
        (t["up"], data[data["score"] > 0]),
        (t["down"], data[data["score"] < 0]),
        (t["muted"], data[data["score"] == 0]),
    ):
        _add_headlines(fig, part, colour, t)
    fig.add_hline(y=0, line={"color": t["axis"], "width": 1})
    fig.update_yaxes(range=[-1.1, 1.1], tickvals=[-1, 0, 1], ticktext=["negative", "0", "positive"])
    fig.update_xaxes(tickformat="%d %b", showspikes=False)
    fig.update_layout(hovermode="closest")
    fig.update_layout(margin={"l": 72, "r": 24})
    return finish(fig, mode, title, sub, synthetic, height=320)
