"""Colour schemes, the one chart template and the Plotly toolbar settings."""

import html
import textwrap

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


TITLE_WIDTH, SUBTITLE_WIDTH = 38, 54  # letters that fit across a phone
LINE = 21  # pixels from one line of the heading to the next


def rgba(colour: str, alpha: float) -> str:
    red, green, blue = (int(colour[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({red},{green},{blue},{alpha})"


def _styled(text: str, style: str) -> str:
    return f'<span style="{style}">{text}</span>'


def _heading_lines(tokens: dict, title: str, subtitle: str, synthetic: bool) -> list[str]:
    """The SYNTHETIC DATA tag, the bold title and the muted subtitle, short enough for a phone.

    The tag is part of the figure, so that exported images carry it.
    """
    lines = []
    if synthetic:
        style = f"font-size:12px;font-weight:600;fill:{tokens['warn_text']}"
        lines.append(_styled("SYNTHETIC DATA", style))
    for line in textwrap.wrap(title, TITLE_WIDTH):
        lines.append(f"<b>{html.escape(line, quote=False)}</b>")
    style = f"font-size:13px;font-weight:400;fill:{tokens['muted']}"
    for line in textwrap.wrap(subtitle, SUBTITLE_WIDTH):
        lines.append(_styled(html.escape(line, quote=False), style))
    return lines


def _heading(lines: list[str], height: int) -> dict:
    """The heading at the top left of the figure."""
    return dict(
        text="<br>".join(lines),
        font={"size": 16, "weight": 600},
        x=0,
        xref="container",
        xanchor="left",
        y=1 - 26 / height,
        yref="container",
        yanchor="top",
        pad={"l": 16},
    )


def _layout(tokens: dict, heading: dict, legend: bool) -> go.Layout:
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
        margin={"l": 56, "r": 72, "b": 40},
        xaxis=axis | crosshair | {"showgrid": False},
        yaxis=axis | {"gridcolor": tokens["grid"], "gridwidth": 1, "automargin": True},
        hovermode="x unified",
        hoversubplots="axis",
        hoverlabel={
            "bgcolor": tokens["surface"],
            "bordercolor": tokens["axis"],
            "font": {"family": FONT, "size": 13, "color": tokens["ink"]},
        },
        legend={  # beneath the plot, where a phone can wrap it without covering the heading
            "bgcolor": "rgba(0,0,0,0)",
            "orientation": "h",
            "x": 0,
            "xanchor": "left",
            "yref": "container",
            "y": 0,
            "yanchor": "bottom",
        },
        modebar={
            "bgcolor": "rgba(0,0,0,0)",
            "color": tokens["muted"],
            "activecolor": tokens["accent"],
        },
        separators=".,",
        uirevision="stockrec",
        showlegend=legend,
    )


def finish(
    fig: go.Figure,
    mode: str,
    title: str,
    subtitle: str = "",
    synthetic: bool = False,
    height: int = 420,
) -> go.Figure:
    """Apply the shared look to `fig` and return it. Settings made on `fig` itself win.

    `height` and the top margin are for a heading of two lines. More lines make both larger.
    """
    tokens = TOKENS[mode]
    named = [
        trace
        for trace in fig.data
        if getattr(trace, "showlegend", False) is not False and trace.name
    ]
    legend = len(named) > 1 and fig.layout.showlegend is not False  # one series needs none
    lines = _heading_lines(tokens, title, subtitle, synthetic)
    extra = LINE * max(len(lines) - 2, 0)
    top = fig.layout.margin.t or 64
    heading = _heading(lines, height + extra)
    template = go.layout.Template(layout=_layout(tokens, heading, legend))
    fig.update_layout(template=template, height=height + extra, modebar_orientation="v")
    fig.update_layout(margin_t=top + extra)
    return fig
