"""Colour schemes, the one chart template and the Plotly toolbar settings."""

import html

import plotly.graph_objects as go

TOKENS = {
    "light": {
        "base": "light",
        "page": "#f3f6f7",
        "surface": "#ffffff",
        "raised": "#e9eef0",
        "ink": "#17252f",
        "muted": "#52646f",
        "grid": "#e3e9ec",
        "axis": "#b9c5cb",
        "accent": "#0b6e64",
        "up": "#1f6fb2",
        "down": "#bf4e13",
        "mid": "#e7ecee",
        "warn_text": "#8a5a00",
        "warn_mark": "#d99100",
    },
    "dark": {
        "base": "dark",
        "page": "#0d1317",
        "surface": "#141b21",
        "raised": "#1b242b",
        "ink": "#e4ebef",
        "muted": "#9aabb6",
        "grid": "#26313a",
        "axis": "#43525d",
        "accent": "#12a594",
        "up": "#4a9ee0",
        "down": "#e07a3f",
        "mid": "#2b3740",
        "warn_text": "#f0b84b",
        "warn_mark": "#f0b84b",
    },
}
# Series order is validated for colour-blind readers: never reorder or cycle it.
TOKENS["light"]["series"] = ["#00897b", "#6a56d6", "#a87400", "#c2418c"]
TOKENS["dark"]["series"] = ["#12a594", "#8f80ea", "#c08a1e", "#d9609f"]

# The other schemes change the accent, the neutrals and the series. Up, down and warning
# colours keep their meaning in every scheme.
TOKENS["blue_light"] = TOKENS["light"] | {
    "page": "#f2f5fa",
    "raised": "#e6ecf5",
    "ink": "#17233a",
    "muted": "#52607a",
    "grid": "#e0e7f1",
    "axis": "#b6c1d3",
    "accent": "#1d64c4",
    "mid": "#e5eaf2",
    "series": ["#1d64c4", "#a87400", "#8a3fa8", "#00897b"],
}
TOKENS["blue_dark"] = TOKENS["dark"] | {
    "page": "#0c111b",
    "surface": "#141a26",
    "raised": "#1b2333",
    "ink": "#e3e9f4",
    "muted": "#9aa8c0",
    "grid": "#262f42",
    "axis": "#435069",
    "accent": "#4a90e2",
    "mid": "#2b364a",
    "series": ["#4a90e2", "#c08a1e", "#b06fd0", "#12a594"],
}
TOKENS["plum_light"] = TOKENS["light"] | {
    "page": "#f8f5f9",
    "raised": "#f0eaf3",
    "ink": "#2a1d30",
    "muted": "#67586e",
    "grid": "#ebe4ee",
    "axis": "#c5b9ca",
    "accent": "#8a3fa8",
    "mid": "#ede8ef",
    "series": ["#8a3fa8", "#00897b", "#a87400", "#1f6fb2"],
}
TOKENS["plum_dark"] = TOKENS["dark"] | {
    "page": "#141017",
    "surface": "#1c1722",
    "raised": "#251e2c",
    "ink": "#eee7f1",
    "muted": "#b0a2b8",
    "grid": "#322a3a",
    "axis": "#54475e",
    "accent": "#b06fd0",
    "mid": "#393042",
    "series": ["#b06fd0", "#12a594", "#c08a1e", "#4a90e2"],
}
SCHEMES = {
    "Teal": {"light": "light", "dark": "dark"},
    "Blue": {"light": "blue_light", "dark": "blue_dark"},
    "Plum": {"light": "plum_light", "dark": "plum_dark"},
}

FONT = '"Source Sans", "Source Sans Pro", system-ui, sans-serif'
CONFIG = {
    "displaylogo": False,
    "responsive": True,
    "toImageButtonOptions": {"format": "png", "scale": 3},
    "modeBarButtonsToRemove": ["lasso2d", "autoScale2d"],
}


def rgba(colour: str, alpha: float) -> str:
    red, green, blue = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def _heading(tokens: dict, title: str, subtitle: str, height: int) -> dict:
    """Bold title with an optional muted subtitle, at the top left of the figure."""
    text = f"<b>{html.escape(title, quote=False)}</b>"
    if subtitle:
        style = f"font-size:13px;font-weight:400;fill:{tokens['muted']}"
        text += f'<br><span style="{style}">{html.escape(subtitle, quote=False)}</span>'
    return dict(
        text=text,
        font={"size": 16, "weight": 600},
        x=0,
        xref="container",
        xanchor="left",
        y=1 - 26 / height,
        yref="container",
        yanchor="top",
        pad={"l": 16},
    )


def _layout(tokens: dict, heading: dict, top: int, legend: bool) -> go.Layout:
    """The shared fonts, colours, axes, hover and legend."""
    axis = dict(
        linecolor=tokens["axis"],
        tickfont={"size": 12},
        title_font={"size": 12},
        zeroline=False,
    )
    crosshair = dict(
        showspikes=True,
        spikemode="across",
        spikesnap="data",
        spikedash="solid",
        spikethickness=1,
        spikecolor=tokens["axis"],
    )
    return go.Layout(
        font={"family": FONT, "size": 12, "color": tokens["ink"]},
        title=heading,
        paper_bgcolor=tokens["surface"],
        plot_bgcolor=tokens["surface"],
        colorway=tokens["series"],
        margin={"l": 56, "r": 72, "t": top, "b": 40},
        xaxis=axis | crosshair | {"showgrid": False},
        yaxis=axis | {"gridcolor": tokens["grid"], "gridwidth": 1, "automargin": True},
        hovermode="x unified",
        hoversubplots="axis",
        hoverlabel={
            "bgcolor": tokens["surface"],
            "bordercolor": tokens["axis"],
            "font": {"family": FONT, "size": 13, "color": tokens["ink"]},
        },
        legend={"orientation": "h", "x": 0, "y": 1, "xanchor": "left", "yanchor": "bottom"},
        modebar={
            "bgcolor": "rgba(0,0,0,0)",
            "color": tokens["muted"],
            "activecolor": tokens["accent"],
        },
        separators=".,",
        uirevision="stockrec",
        showlegend=legend,
    )


def _stamp_synthetic(fig: go.Figure, tokens: dict, top: int) -> None:
    """Mark the figure itself, so that exported images carry the label."""
    fig.add_annotation(
        name="synthetic",
        text="SYNTHETIC DATA",
        font={"size": 12, "color": tokens["warn_text"], "weight": 600},
        showarrow=False,
        xref="paper",
        yref="paper",
        x=1,
        y=1,
        xanchor="right",
        yanchor="bottom",
        xshift=(fig.layout.margin.r or 72) - 34,  # left of the toolbar
        yshift=(fig.layout.margin.t or top) - 34,  # on the title line, clear of subtitles
    )


def finish(
    fig: go.Figure,
    mode: str,
    title: str,
    subtitle: str = "",
    synthetic: bool = False,
    height: int = 420,
) -> go.Figure:
    """Apply the shared look to `fig` and return it. Settings made on `fig` itself win."""
    tokens = TOKENS[mode]
    named = [
        trace
        for trace in fig.data
        if getattr(trace, "showlegend", False) is not False and trace.name
    ]
    legend = len(named) > 1 and fig.layout.showlegend is not False  # one series needs none
    top = 88 if legend else 64
    heading = _heading(tokens, title, subtitle, height)
    template = go.layout.Template(layout=_layout(tokens, heading, top, legend))
    fig.update_layout(template=template, height=height, modebar_orientation="v")
    if synthetic:
        _stamp_synthetic(fig, tokens, top)
    return fig
