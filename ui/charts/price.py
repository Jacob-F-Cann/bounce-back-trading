"""The stock price chart: candles, averages and typical range over volume and drawdown panes."""

import pandas as pd
import plotly.graph_objects as go

from ui.charts.common import empty_figure, note
from ui.theme import TOKENS, finish, rgba

# Shared look of the two edges of a typical-range band.
BAND_EDGE = {"mode": "lines", "line": {"width": 0}, "showlegend": False, "hoverinfo": "skip"}


def _iso(dates) -> list[str]:
    """Category labels for the date axis, which therefore has no weekend gaps."""
    return [d.strftime("%Y-%m-%d") for d in dates]


def _add_candles(fig: go.Figure, bars: pd.DataFrame, t: dict) -> None:
    fig.add_candlestick(
        x=_iso(bars.index),
        open=bars["open"],
        high=bars["high"],
        low=bars["low"],
        close=bars["close"],
        increasing={"line": {"color": t["up"], "width": 1}, "fillcolor": t["surface"]},
        decreasing={"line": {"color": t["down"], "width": 1}, "fillcolor": t["down"]},
        name="Price",
        showlegend=False,
        yhoverformat=",.2f",
    )


def _add_moving_averages(fig, bars: pd.DataFrame, averages: pd.DataFrame, t: dict) -> None:
    for colour, name in zip(t["series"], averages.columns, strict=False):
        line = {"color": colour, "width": 1.6}
        fig.add_scatter(
            x=_iso(bars.index),
            y=averages[name],
            name=name,
            line=line,
            hovertemplate="%{y:,.2f}",
        )


def _price_bounds(bars: pd.DataFrame, averages: pd.DataFrame) -> tuple[float, float]:
    """Lowest and highest value that the candles and averages reach."""
    low, high = bars["low"].min(), bars["high"].max()
    if averages.size:
        low = min(low, averages.min().min())
        high = max(high, averages.max().max())
    return low, high


def _cone_steps(last_date: pd.Timestamp, cone: pd.DataFrame, weekly: bool):
    """The rows of `cone` to draw, with their dates; every fifth row on a weekly chart."""
    steps = len(cone) - 1
    picks = sorted({*range(0, steps, 5 if weekly else 1), steps})
    ahead = pd.bdate_range(last_date, periods=steps + 1)[picks]
    return ahead, cone.iloc[picks]


def _add_typical_range(fig, dates, band: pd.DataFrame, history_length: int, t: dict) -> None:
    """The 80% and 50% bands and their middle, right of a divider after the last bar."""
    x = _iso(dates)
    for low, high in (("lo80", "hi80"), ("lo50", "hi50")):
        fig.add_scatter(x=x, y=band[low], **BAND_EDGE)
        fig.add_scatter(x=x, y=band[high], fill="tonexty", fillcolor=rgba(t["muted"], 0.17))
        fig.data[-1].update(BAND_EDGE)
    fig.add_scatter(
        x=x[1:],
        y=band["mid"].iloc[1:],
        line={"color": t["muted"], "width": 1.5, "dash": "dot"},
        customdata=band[["lo80", "hi80"]].iloc[1:],
        hovertemplate="%{customdata[0]:,.2f} to %{customdata[1]:,.2f} (80%)",
        name="Typical range",
        showlegend=False,
    )
    divider = {"color": t["axis"], "width": 1, "dash": "dot"}
    fig.add_vline(x=history_length - 0.5, line=divider)
    note(fig, "typical range, not a forecast", t["muted"], 1, 1, xanchor="right")


def _add_earnings_markers(fig, earnings: pd.DataFrame, days: list, height: float, t: dict):
    """A triangle under each filing on the axis, hollow if its date is only an estimate."""
    axis = pd.DatetimeIndex(days)
    marked, symbols, texts = [], [], []
    for date, estimated in zip(earnings["date"], earnings["estimated"], strict=True):
        if days[0] <= date <= days[-1]:
            marked.append(days[axis.searchsorted(date)])  # the next date the axis has
            symbols.append("triangle-up-open" if estimated else "triangle-up")
            texts.append("Earnings (est.)" if estimated else "Earnings")
    if not marked:
        return
    fig.add_scatter(
        x=_iso(marked),
        y=[height] * len(marked),
        mode="markers",
        marker={"symbol": symbols, "size": 11, "color": t["ink"]},
        text=texts,
        hovertemplate="%{text}",
        name="Earnings",
        showlegend=False,
    )


def _add_volume_pane(fig, bars: pd.DataFrame, t: dict) -> None:
    colours = [t["up"] if up else t["down"] for up in bars["close"] >= bars["open"]]
    marker = {"color": colours, "opacity": 0.45, "line": {"width": 0}}
    fig.add_bar(
        x=_iso(bars.index),
        y=bars["volume"],
        marker=marker,
        yaxis="y2",
        name="Volume",
        showlegend=False,
    )
    fig.data[-1].hovertemplate = "%{y:.3s}"


def _add_drawdown_pane(fig, bars: pd.DataFrame, t: dict) -> None:
    fig.add_scatter(
        x=_iso(bars.index),
        y=bars["drawdown"],
        yaxis="y3",
        fill="tozeroy",
        fillcolor=rgba(t["down"], 0.16),
        line={"color": t["down"], "width": 1.4},
        hovertemplate="%{y:.1%}",
        name="Drawdown",
        showlegend=False,
    )


def _set_date_axis(fig, days: list) -> None:
    """A shared category axis with about seven date ticks."""
    labels = _iso(days)
    every = max(1, len(labels) // 7)
    ticks = list(range(every // 2, len(labels), every))
    form = "%b<br>%Y" if len(days) > 80 else "%d<br>%b"  # two lines, to fit a phone
    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=labels,
        tickvals=[labels[i] for i in ticks],
        ticktext=[days[i].strftime(form) for i in ticks],
        tickangle=0,
        anchor="y3",
        rangeslider_visible=False,
        range=[-1, len(labels)],
    )


def _set_panes(fig, low: float, high: float, span: float, t: dict) -> None:
    """Price on top, then volume, then drawdown, each lower pane with its own heading."""
    fig.update_layout(
        yaxis={"domain": [0.42, 1], "range": [low - 0.08 * span, high + 0.03 * span]},
        yaxis2={"domain": [0.23, 0.36], "tickformat": "~s", "nticks": 3},
        yaxis3={"domain": [0, 0.17], "tickformat": ".0%", "nticks": 4, "rangemode": "tozero"},
        legend={"traceorder": "normal"},
        margin={"t": 84, "b": 56},  # room for the typical range note, and for two-line dates
    )
    fig.update_yaxes(gridcolor=t["grid"], tickfont_size=12)
    for heading, y in (("Volume", 0.365), ("Drawdown from peak", 0.175)):
        note(fig, heading, t["muted"], 0, y)


def _add_last_price_tag(fig, bars: pd.DataFrame, t: dict) -> None:
    last = bars["close"].dropna().iloc[-1]
    box = {"bgcolor": t["ink"], "borderpad": 3, "xshift": 4, "yanchor": "middle"}
    note(fig, f"{last:,.2f}", t["surface"], 1, last, yref="y", **box)


def price(bars, averages, cone=None, earnings=None, weekly=False, *, mode="light", synthetic=False):
    """`bars`: OHLCV and `drawdown` by date. `averages`: one column per line, same index.
    `cone`: views.spread_cone output. `earnings`: columns date and estimated."""
    title = "Price, volume and drawdown"
    sub = f"{'Weekly' if weekly else 'Daily'} bars. Hollow = up, solid = down."
    if bars.empty or bars["close"].isna().all():
        return empty_figure("No price history for this stock.", mode, title, synthetic)
    t = TOKENS[mode]
    fig = go.Figure()
    _add_candles(fig, bars, t)
    _add_moving_averages(fig, bars, averages, t)

    low, high = _price_bounds(bars, averages)
    days = list(bars.index)  # every date on the axis, including those ahead of the last bar
    if cone is not None and not cone.empty:
        ahead, band = _cone_steps(days[-1], cone, weekly)
        _add_typical_range(fig, ahead, band, len(bars), t)
        days += list(ahead[1:])
        low, high = min(low, band["lo80"].min()), max(high, band["hi80"].max())
    span = (high - low) or 1.0

    if earnings is not None:
        _add_earnings_markers(fig, earnings, days, low - 0.04 * span, t)
    _add_volume_pane(fig, bars, t)
    _add_drawdown_pane(fig, bars, t)
    _set_date_axis(fig, days)
    _set_panes(fig, low, high, span, t)
    _add_last_price_tag(fig, bars, t)
    return finish(fig, mode, title, sub, synthetic, height=640)
