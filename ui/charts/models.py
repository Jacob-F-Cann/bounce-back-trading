"""Classifier diagnostics: ROC, precision-recall, calibration and SHAP charts."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui.charts.common import diverging, empty_figure, note
from ui.theme import TOKENS, finish

FLAGGED_SHARE = 0.2  # the share of names the app warns about, marked on each curve
# The legend sits in the corner of the plot that the curves leave empty.
LEGEND = {"orientation": "v", "bgcolor": "rgba(0,0,0,0)"}
ROC_LEGEND = LEGEND | {"x": 1, "xanchor": "right", "y": 0.02, "yanchor": "bottom"}
PRECISION_LEGEND = LEGEND | {"x": 1, "xanchor": "right", "y": 1, "yanchor": "top"}
CURVE_MARGIN = {"l": 72, "r": 24, "b": 56, "t": 72}


def _add_curves(fig: go.Figure, sweep: pd.DataFrame, x: str, y: str, labels: dict, t: dict):
    """One line per scorer, the model boldest, with a dot where the app draws its line."""
    colours = [t["accent"], *t["series"][1:], t["muted"]]
    for (scorer, label), colour in zip(labels.items(), colours, strict=False):
        curve = sweep.loc[scorer]
        is_model = scorer == "model"
        fig.add_scatter(
            x=curve[x],
            y=curve[y],
            mode="lines",
            name=label,
            line={"color": colour, "width": 3 if is_model else 1.5},
            customdata=curve.index,
            hovertemplate="%{x:.0%}, %{y:.0%} when %{customdata:.0%} are flagged",
        )
        point = curve.loc[[FLAGGED_SHARE]]
        fig.add_scatter(
            x=point[x],
            y=point[y],
            mode="markers",
            marker={
                "color": colour,
                "size": 11 if is_model else 7,
                "line": {"width": 2, "color": t["surface"]},
            },
            showlegend=False,
            hoverinfo="skip",
        )


def _has_curves(sweep: pd.DataFrame) -> bool:
    return not sweep.empty and not sweep.isna().all().all()


def roc(sweep: pd.DataFrame, labels: dict, *, mode="light", synthetic=False) -> go.Figure:
    """`sweep`: diagnostics.threshold_sweep output. `labels`: scorer -> legend text."""
    title = "ROC curve"
    if not _has_curves(sweep):
        return empty_figure("No test results yet.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure()
    _add_curves(fig, sweep, "false_alarms", "recall", labels, t)
    diagonal = {"color": t["axis"], "width": 1.5, "dash": "dash"}
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=diagonal, layer="below")
    note(fig, "guessing", t["muted"], 0.7, 0.62, xref="x", yref="y")
    fig.update_xaxes(title="false alarms: share of the misses flagged", tickformat=".0%")
    fig.update_yaxes(title="share of the hits caught", tickformat=".0%", range=[0, 1.02])
    fig.update_layout(hovermode="closest", margin=CURVE_MARGIN, legend=ROC_LEGEND)
    return finish(fig, mode, title, "Higher and further left is better.", synthetic)


def precision_recall(
    sweep: pd.DataFrame, chance: float, labels: dict, *, mode="light", synthetic=False
) -> go.Figure:
    """`chance` is the share of all stock-dates that were hits."""
    title = "Precision-recall curve"
    if not _has_curves(sweep):
        return empty_figure("No test results yet.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure()
    _add_curves(fig, sweep, "recall", "precision", labels, t)
    fig.add_hline(y=chance, line={"color": t["axis"], "width": 1.5, "dash": "dash"}, layer="below")
    note(fig, f"guessing {chance:.0%}", t["muted"], 0, chance, xref="x", yref="y")
    top = max(sweep["precision"].max(), chance) * 1.5  # room for the legend above the lines
    fig.update_xaxes(title="share of the hits caught (recall)", tickformat=".0%")
    fig.update_yaxes(title="flags that were right", tickformat=".0%", range=[0, top])
    fig.update_layout(hovermode="closest", margin=CURVE_MARGIN, legend=PRECISION_LEGEND)
    return finish(fig, mode, title, "Higher is better.", synthetic)


def calibration(table: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    """`table`: diagnostics.calibration output."""
    title, sub = "Calibration", "On the dashed line, a 40% chance comes true 40% of the time."
    if table.empty or table["observed"].isna().all():
        return empty_figure("Too few test results to check.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure()
    fig.add_scatter(
        x=table["predicted"],
        y=table["observed"],
        mode="lines+markers",
        line={"color": t["accent"], "width": 2.5},
        marker={"size": 10, "line": {"width": 2, "color": t["surface"]}},
        customdata=table["n"],
        hovertemplate="Said %{x:.0%}, happened %{y:.0%}<br>%{customdata:,} cases<extra></extra>",
    )
    top = min(1.0, 1.15 * table[["predicted", "observed"]].max().max())
    line = {"color": t["axis"], "width": 1.5, "dash": "dash"}
    fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line=line, layer="below")
    fig.update_xaxes(title="chance the model gave", tickformat=".0%", range=[0, top])
    fig.update_yaxes(title="how often it happened", tickformat=".0%", range=[0, top])
    fig.update_layout(hovermode="closest", margin={"l": 72, "r": 24, "b": 56})
    return finish(fig, mode, title, sub, synthetic)


def _swarm_offsets(values: pd.Series) -> np.ndarray:
    """Vertical offsets that stop dots with similar values from hiding each other."""
    spread = values.max() - values.min()
    cell = np.floor((values - values.min()) / (spread or 1.0) * 60)
    place = values.groupby(cell).cumcount().to_numpy()
    steps = (place + 1) // 2 * np.where(place % 2, 1, -1)
    return 0.38 * steps / max(np.abs(steps).max(), 8)


def _row_labels(index: pd.Index) -> list[str]:
    """Hover names: the ticker, with its date if there is one."""
    if isinstance(index, pd.MultiIndex):
        return [f"{ticker}, {date:%d %b %Y}" for date, ticker in index]
    return list(index)


def shap_beeswarm(
    contributions: pd.DataFrame,
    ranks: pd.DataFrame,
    names: dict,
    dots: str,
    *,
    mode="light",
    synthetic=False,
) -> go.Figure:
    """`contributions` and `ranks`: rows x input. Inputs are drawn most important first.

    `dots` says what one dot is.
    """
    title = "SHAP beeswarm"
    sub = f"{dots} Right pushes the chance up, left pushes it down."
    if contributions.empty or contributions.isna().all().all():
        return empty_figure("No model scores to explain.", mode, title, synthetic)
    t = TOKENS[mode]
    order = contributions.abs().mean().sort_values(ascending=False).index
    fig = go.Figure()
    for row, column in enumerate(order):
        values = contributions[column]
        fig.add_scatter(
            x=values,
            y=row + _swarm_offsets(values),
            mode="markers",
            marker={
                "size": 7 if len(contributions) < 300 else 5,
                "color": ranks[column],
                "colorscale": diverging(t),
                "cmin": -0.5,
                "cmax": 0.5,
                "line": {"width": 0.5, "color": t["axis"]},
                "showscale": row == 0,
                "colorbar": {
                    "tickvals": [-0.45, 0.45],
                    "ticktext": ["low", "high"],
                    "title": {"text": "input", "font": {"size": 12}},
                    "thickness": 10,
                    "outlinewidth": 0,
                },
            },
            customdata=100 * (ranks[column] + 0.5),
            text=_row_labels(values.index),
            hovertemplate="<b>%{text}</b><br>" + names[column] + ": higher than "
            "%{customdata:.0f}% of stocks<extra></extra>",
            showlegend=False,
        )
    fig.add_vline(x=0, line={"color": t["axis"], "width": 1.5}, layer="below")
    fig.update_xaxes(title="effect on the model's score (log-odds)", showspikes=False)
    fig.update_yaxes(
        tickvals=list(range(len(order))),
        ticktext=[names[column] for column in order],
        range=[len(order) - 0.5, -0.5],
        showgrid=False,
    )
    fig.update_layout(hovermode="closest", margin={"r": 72, "b": 56})
    return finish(fig, mode, title, sub, synthetic, height=520)


def shap_waterfall(steps: pd.DataFrame, who: str, *, mode="light", synthetic=False) -> go.Figure:
    """`steps`: views.probability_steps output; `who`: the stock and model, for the title."""
    title = f"SHAP waterfall, {who}"
    sub = "From the average score to this stock's chance, one input at a time."
    if steps.empty or steps.isna().all().all():
        return empty_figure("The model did not score this stock.", mode, title, synthetic)
    t = TOKENS[mode]
    change = steps["after"] - steps["before"]
    fig = go.Figure(
        go.Bar(
            x=change,
            base=steps["before"],
            y=list(steps.index),
            orientation="h",
            marker={"color": [t["up"] if c >= 0 else t["down"] for c in change]},
            text=[f"{100 * c:+.1f}" for c in change],
            textposition="outside",
            textfont={"size": 12, "color": t["ink"]},
            cliponaxis=False,
            customdata=steps["after"],
            hovertemplate="%{y}: %{text} points, to %{customdata:.0%}<extra></extra>",
        )
    )
    start, end = steps["before"].iloc[0], steps["after"].iloc[-1]
    for value, text, colour in ((start, "start", t["muted"]), (end, "this stock", t["ink"])):
        fig.add_vline(x=value, line={"color": colour, "width": 1.5, "dash": "dot"}, layer="below")
        below = 0 if text == "start" else 1
        note(
            fig,
            f"{text} {value:.0%}",
            colour,
            value,
            below,
            xref="x",
            xanchor="center",
            yanchor="top" if below == 0 else "bottom",
        )
    reached = steps[["before", "after"]]
    pad = max(0.12 * (reached.max().max() - reached.min().min()), 0.02)
    limits = [reached.min().min() - pad, reached.max().max() + pad]
    fig.update_xaxes(range=limits, visible=False)
    fig.update_yaxes(autorange="reversed", showgrid=False, ticksuffix="  ")
    fig.update_layout(bargap=0.35, hovermode="closest", showlegend=False, margin={"t": 90})
    return finish(fig, mode, title, sub, synthetic, height=440)


def shap_scatter(
    values: pd.Series,
    ranks: pd.Series,
    partner: pd.Series,
    name: str,
    partner_name: str,
    *,
    mode="light",
    synthetic=False,
) -> go.Figure:
    """One input's effect against its own rank, coloured by the input it works with."""
    title, sub = f"{name[0].upper()}{name[1:]}", f"Colour: {partner_name}."
    if values.empty or values.isna().all():
        return empty_figure("No model scores to explain.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure(
        go.Scatter(
            x=100 * (ranks + 0.5),
            y=values,
            mode="markers",
            marker={
                "size": 5,
                "color": partner,
                "colorscale": diverging(t),
                "cmin": -0.5,
                "cmax": 0.5,
                "colorbar": {
                    "tickvals": [-0.45, 0.45],
                    "ticktext": ["low", "high"],
                    "thickness": 10,
                    "outlinewidth": 0,
                },
            },
            customdata=100 * (partner + 0.5),
            text=_row_labels(values.index),
            hovertemplate="<b>%{text}</b><br>"
            + name
            + ": higher than %{x:.0f}% of stocks<br>"
            + partner_name
            + ": higher than %{customdata:.0f}%<br>effect %{y:+.2f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line={"color": t["axis"], "width": 1.5}, layer="below")
    fig.update_xaxes(title="rank among stocks that day, 0 to 100", showspikes=False)
    fig.update_yaxes(title="effect (log-odds)")
    fig.update_layout(hovermode="closest", margin={"l": 72, "r": 72, "b": 56})
    return finish(fig, mode, title, sub, synthetic, height=360)
