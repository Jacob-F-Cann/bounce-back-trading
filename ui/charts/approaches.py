"""Charts that explain modelling approaches: what each one learned, and how each one scored."""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ui.charts.common import empty_figure, note, swarm_offsets
from ui.theme import TOKENS, finish, rgba

TOP_CHANCE = 0.8  # where the maps' colour scale ends
MAPS_ACROSS = 2  # as many as a phone can show
DAYS_TITLE = "days until the next earnings report"
MOVES_TITLE = "how much the stock usually moves"
MOVES_TICKS = {"tickvals": [0, 50, 100], "ticktext": ["least", "middle", "most"]}
HOVER = "Report in %{x} days<br>Moves more than %{y}% of stocks<br>Chance %{z:.0%}<extra></extra>"


def _heat(table: pd.DataFrame, t: dict, bar: bool = True) -> go.Heatmap:
    return go.Heatmap(
        x=list(table.columns),
        y=list(table.index),
        z=table.to_numpy(),
        zmin=0,
        zmax=TOP_CHANCE,
        colorscale=[[0, t["raised"]], [1, t["accent"]]],
        showscale=bar,
        colorbar={"tickformat": ".0%", "thickness": 10, "outlinewidth": 0, "title": "chance"},
        hovertemplate=HOVER,
    )


def learned_map(
    table: pd.DataFrame, title: str, subtitle: str = "", *, mode="light", synthetic=False
) -> go.Figure:
    """The chance an approach gives for each usual move (rows) and days to a report (columns)."""
    if table.empty or table.isna().all().all():
        return empty_figure("Nothing learned yet.", mode, title, synthetic, subtitle)
    fig = go.Figure(_heat(table, TOKENS[mode]))
    fig.update_xaxes(title=DAYS_TITLE, showspikes=False)
    fig.update_yaxes(title=MOVES_TITLE, showgrid=False, **MOVES_TICKS)
    fig.update_layout(hovermode="closest", margin={"l": 72, "r": 24, "b": 56})
    return finish(fig, mode, title, subtitle, synthetic, height=380)


def learned_maps(table: pd.DataFrame, *, mode="light", synthetic=False) -> go.Figure:
    """One small map per approach, in order. `table` is indexed by approach, then usual move."""
    title = "What they learned"
    subtitle = "Stronger colour means a higher chance."
    if table.empty or table.isna().all().all():
        return empty_figure("Nothing learned yet.", mode, title, synthetic)
    names = list(dict.fromkeys(table.index.get_level_values(0)))
    n_rows = -(-len(names) // MAPS_ACROSS)
    fig = make_subplots(
        n_rows,
        MAPS_ACROSS,
        subplot_titles=names,
        shared_xaxes=True,
        shared_yaxes=True,
        horizontal_spacing=0.05,
        vertical_spacing=0.08,
    )
    fig.update_annotations(font_size=13)
    for place, name in enumerate(names):
        heat = _heat(table.loc[name], TOKENS[mode], bar=place == 0)
        fig.add_trace(heat, row=place // MAPS_ACROSS + 1, col=place % MAPS_ACROSS + 1)
    fig.update_xaxes(showspikes=False)
    fig.update_xaxes(title="days to report", row=n_rows)
    fig.update_yaxes(showgrid=False, **MOVES_TICKS)
    fig.update_layout(hovermode="closest", margin={"l": 72, "r": 24, "t": 104, "b": 56})
    return finish(fig, mode, title, subtitle, synthetic, height=140 + 180 * n_rows)


def learned_curve(
    table: pd.DataFrame, main: str, title: str, subtitle="", *, mode="light", synthetic=False
) -> go.Figure:
    """Chance against days to a report. `main` is bold, `Truth` is dashed, the rest are faint."""
    if table.empty or table.isna().all().all():
        return empty_figure("Nothing learned yet.", mode, title, synthetic, subtitle)
    t = TOKENS[mode]
    fig = go.Figure()
    for name in sorted(table, key=lambda name: (name == main, name == "Truth")):
        faint = name not in (main, "Truth")
        line = {"color": t["accent"], "width": 3}
        if name == "Truth":
            line = {"color": t["ink"], "width": 1.5, "dash": "dash"}
        elif faint:
            line = {"color": rgba(t["muted"], 0.45), "width": 1.2}
        fig.add_scatter(
            x=table.index,
            y=table[name],
            mode="lines",
            name=name,
            line=line,
            showlegend=not faint,
            hoverinfo="skip" if faint else None,
            hovertemplate=None if faint else "%{y:.0%}",
        )
    fig.update_xaxes(title=DAYS_TITLE)
    fig.update_yaxes(title="chance of a 5% day", tickformat=".0%", range=[0, 1])
    fig.update_layout(margin={"l": 72, "r": 24, "b": 56})
    return finish(fig, mode, title, subtitle, synthetic, height=380)


def search_tries(
    tries: pd.DataFrame, app_score: float, lowest: float = 0.8, *, mode="light", synthetic=False
) -> go.Figure:
    """A dot per try, a row per approach, the best on top. Tries under `lowest` are counted."""
    title = "Every model tried, by approach"
    scores = tries["auc"].dropna()
    if scores.empty:
        return empty_figure("No tries yet.", mode, title, synthetic)
    t = TOKENS[mode]
    shown = scores[scores >= lowest]
    best = scores.groupby(level="approach").max().sort_values()
    fig = go.Figure()
    for row, (approach, top) in enumerate(best.items()):
        own = shown.loc[approach]
        fig.add_scatter(
            x=own,
            y=row + swarm_offsets(own),
            mode="markers",
            marker={"size": 7, "color": rgba(t["muted"], 0.5)},
            text=own.index,
            hovertemplate="%{text}<br>%{x:.4f}<extra></extra>",
        )
        fig.add_scatter(
            x=[top],
            y=[row],
            mode="markers",
            marker={"size": 12, "color": t["accent"], "line": {"width": 2, "color": t["surface"]}},
            hovertemplate="best: %{x:.4f}<extra></extra>",
        )
    fig.add_vline(x=app_score, line={"color": t["ink"], "width": 1.5, "dash": "dash"})
    label = f"the app's model now {app_score:.4f}"
    note(fig, label, t["muted"], app_score, 1, xref="x", xanchor="right", xshift=-6, yanchor="top")
    fig.update_xaxes(title="score on 2006 to 2017 (AUC)", range=[lowest, best.max() + 0.002])
    fig.update_yaxes(
        tickvals=list(range(len(best))),
        ticktext=[f"{name}  <br><b>{top:.4f}</b>  " for name, top in best.items()],
        range=[-0.6, len(best) - 0.2],
        showgrid=False,
    )
    fig.update_layout(hovermode="closest", showlegend=False, margin={"l": 72, "r": 24, "b": 56})
    hidden = len(scores) - len(shown)
    sub = "Best score in bold."
    if hidden:
        sub += f" {hidden} tries under {lowest:.2f} not shown."
    return finish(fig, mode, title, sub, synthetic, height=120 + 72 * len(best))


def input_gains(
    gains: pd.Series, model: str = "the best boosted trees", *, mode="light", synthetic=False
) -> go.Figure:
    """What new inputs added to the score of `model`, largest first."""
    title = "What new inputs added"
    if gains.dropna().empty:
        return empty_figure("No inputs tried yet.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure(go.Bar(x=gains, y=list(gains.index), orientation="h"))
    fig.update_traces(
        marker={"color": t["accent"], "cornerradius": 4},
        hovertemplate="%{x:+.4f}<extra></extra>",
    )
    # The values stand beside the names, where bars left of zero cannot cover them.
    labels = [f"{gain:+.4f}" if abs(gain) >= 0.00005 else "0.0000" for gain in gains]
    fig.update_yaxes(
        tickvals=list(gains.index),
        ticktext=[
            f"{name}  <b>{label}</b>  " for name, label in zip(gains.index, labels, strict=True)
        ],
        autorange="reversed",
        showgrid=False,
    )
    fig.update_xaxes(visible=False)
    fig.update_layout(bargap=0.4, hovermode="closest", showlegend=False)
    subtitle = f"Each bar: added to {model}. Higher is better."
    return finish(fig, mode, title, subtitle, synthetic, height=120 + 34 * len(gains))
