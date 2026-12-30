"""Stock page: one ticker's warnings, price chart, rankings, neighbours and headlines."""

import numpy as np
import pandas as pd
import streamlit as st

from app_pages import ai_era, headlines, saving, shap_views
from app_pages.view import SPANS, View, cut_to_span
from stockrec import diagnostics, earnings, views
from ui import charts
from ui.components import Figure, badges, chart, download, figures, go_to, pick, table_of
from ui.flags import FROTH_NOTE, WARNINGS, active_warnings

CONE_NOTE = (
    "Typical range if recent volatility continues. Not a forecast; centred on the last price."
)
FILING_NOTE = (
    "Filing date, which can be later than the results announcement. "
    "Dates marked est. are last year's plus 252 trading days."
)
MAX_DAILY_BARS = 504  # longer windows are drawn as weekly bars


def render(view: View) -> None:
    ticker, beside_picker = _ticker_picker(view)
    close = view.data.all_close[ticker].dropna()
    if close.empty:
        st.info("No price history for this stock.")
        return
    saving.save_selection(view, [ticker], "stock page")
    bars = view.data.bars(ticker)
    if ticker in view.table.index:
        _tested_stock(view, ticker, beside_picker, bars, close)
    else:
        _prices_only(view, ticker, bars, close)
    if view.data.synthetic:  # the file must say so too, once it has left the app
        history = bars.assign(data_source="SYNTHETIC DATA")
        download(f"Download simulated {ticker} prices", history, f"{ticker}_simulated.csv")
    else:
        history = bars.assign(data_source=view.data.source)
        download(f"Download {ticker} prices", history, f"{ticker}.csv")


def _prices_only(view: View, ticker: str, bars: pd.DataFrame, close: pd.Series) -> None:
    """A watchlist name outside the universe: its prices and what moves like it."""
    table = close.to_frame()
    figures(
        Figure("Last price", f"{close.iloc[-1]:,.2f}", "In the currency it trades in."),
        Figure("1 day", _formatted(views.window_returns(table, 1)[ticker], "{:+.1%}")),
        Figure("3 months", _formatted(views.window_returns(table, 63)[ticker], "{:+.1%}")),
        Figure("Volatility", _formatted(views.recent_volatility(table)[ticker], "{:.0%}")),
    )
    st.info(
        f"Prices only. {ticker} is on your watchlist but not among the stocks the models were "
        "tested on, so it has no rank, chances or warnings."
    )
    _price_chart(view, ticker, bars, close)
    _similar_names(view, ticker)
    headlines.render(view, ticker)


def _tested_stock(
    view: View, ticker: str, beside_picker, bars: pd.DataFrame, close: pd.Series
) -> None:
    """A universe stock: warnings, model answers, prices, rankings and headlines."""
    row = view.table.loc[ticker]
    with beside_picker:
        badges(row)
    _key_figures(view, row, close)
    _model_answers(view, ticker, row)

    _price_chart(view, ticker, bars, close)
    if row["frothy"]:
        st.caption(FROTH_NOTE)

    _ranking_charts(view, ticker)
    _similar_names(view, ticker)
    headlines.render(view, ticker)


def _ticker_picker(view: View):
    """Return the chosen ticker and the empty column beside the picker."""
    stocks = list(view.table.index.sort_values())
    tickers = sorted({*stocks, *view.prices_only})
    first = next((ticker for ticker in view.watch if ticker in stocks), stocks[0])
    if st.session_state.get("ticker", first) not in tickers:
        st.session_state["ticker"] = first
    left, right = st.columns([1, 3], vertical_alignment="bottom")
    # Session state, once set, wins; a second default would make Streamlit complain.
    index = 0 if "ticker" in st.session_state else tickers.index(first)
    ticker = left.selectbox(
        "Ticker",
        tickers,
        index=index,
        key="ticker",
        bind="query-params",
        persist_state="session",
    )
    return ticker, right


def _formatted(value: float, form: str) -> str:
    return form.format(value) if pd.notna(value) else "n/a"


def _key_figures(view: View, row: pd.Series, close: pd.Series) -> None:
    day_change = close.iloc[-1] / close.iloc[-2] - 1 if len(close) > 1 else np.nan
    rank = "Not ranked"
    if row["passed"]:
        rank = f"{row['rank']} of {view.table['passed'].sum()}"
    figures(
        Figure("Last price", f"{close.iloc[-1]:,.2f}"),
        Figure("1 day", _formatted(day_change, "{:+.1%}")),
        Figure("3 months", _formatted(row["ret_63"], "{:+.1%}")),
        Figure("Volatility", _formatted(row["vol_63"], "{:.0%}"), "3-month, annualised."),
        Figure("Screen rank", rank, row["reasons"] or None),
    )
    if row["reasons"]:
        st.caption(row["reasons"])


def _warning_source(view: View, column: str) -> str:
    """Which model or fallback rule raised a warning."""
    analysis = view.data.analysis
    if column == "risk_flag":
        if analysis.risk.reliable:
            return "the high volatility model"
        return "a simple rule (3-month volatility)"
    if analysis.jump is not None and analysis.jump.reliable:
        return "the 5% day model"
    return "a simple rule (3-month volatility, doubled when a filing is due)"


def _explain_warnings(view: View, row: pd.Series) -> None:
    for column in active_warnings(row):
        warning = WARNINGS[column]
        source = _warning_source(view, column)
        st.markdown(f"{warning.icon} **{warning.label}.** {warning.explanation} From {source}.")


def _chance(row: pd.Series, column: str) -> str:
    return _formatted(row.get(column, np.nan), "{:.0%}")


def _model_answers(view: View, ticker: str, row: pd.Series) -> None:
    """The three models' answers for this stock, any warnings, and why."""
    analysis = view.data.analysis
    st.subheader("What the models say")
    typical_jump = "" if analysis.jump is None else f" Typical: {analysis.jump.chance:.0%}."
    figures(
        Figure(
            "5% day next week",
            _chance(row, "jump_prob"),
            f"Chance of a move of 5% or more in one day, up or down.{typical_jump}",
        ),
        Figure(
            "High volatility next month",
            _chance(row, "risk_prob") if analysis.risk.reliable else "Not proven",
            "Chance of being among the fifth of stocks that swing most. "
            f"Typical: {analysis.risk.chance:.0%}. Shown only if the model has passed its test.",
        ),
        Figure(
            "Beats the market",
            "Can't tell" if analysis.prob is None else _chance(row, "prob_beat"),
            "Shown only if the model has passed its test and is trusted.",
        ),
        key="answers",
    )
    _explain_warnings(view, row)
    _jump_track_record(analysis.jump, row)
    ai_era.stock_note(view, ticker, row)
    shap_views.waterfall(view, ticker, "stock_why")


def _jump_track_record(jumps, row: pd.Series) -> None:
    """What happened in past tests when the model gave a chance like this one."""
    prob = row.get("jump_prob", np.nan)
    if pd.isna(prob):
        st.caption("No 5% day chance: the model needs earnings dates and a passed test.")
        return
    past = diagnostics.calibration(jumps.scored["model"], jumps.scored["jump"])
    bin_number = diagnostics.calibration_bin(pd.Series([prob])).iloc[0]
    text = f"A typical stock has a {jumps.chance:.0%} chance of a 5% day."
    if bin_number in past.index:
        cases = past.loc[bin_number]
        text += (
            f" In past tests, when the model said {10 * bin_number}% to {10 * bin_number + 10}%, "
            f"it happened {cases['observed']:.0%} of the time ({cases['n']:,.0f} cases)."
        )
    else:
        text += " Chances this high or low were too rare in past tests to check."
    st.markdown(text)


def _price_controls() -> tuple[str, list[int], bool]:
    """(window, moving-average lengths, whether to show the typical range)."""
    with st.container(horizontal=True, gap="medium", vertical_alignment="bottom"):
        span = pick("Window", list(SPANS), "2023 on", "span")
        averages = st.segmented_control(
            "Moving averages",
            [20, 50, 200],
            default=[50, 200],
            key="smas",
            selection_mode="multi",
            required=False,
            format_func="SMA {}".format,
            persist_state="session",
        )
        show_range = st.toggle("Typical range", value=True, key="cone", persist_state="session")
    return span, averages, show_range


def _moving_averages(close: pd.Series, lengths: list[int]) -> pd.DataFrame:
    rolled = {f"SMA {length}": close.rolling(length).mean() for length in sorted(lengths)}
    return pd.DataFrame(rolled, index=close.index)


def _filing_marks(view: View, ticker: str) -> pd.DataFrame | None:
    """Past and expected filing dates for the chart, or None if the ticker has none."""
    filed = view.data.earnings
    if filed is None or ticker not in set(filed["ticker"]):
        return None
    own = filed[filed["ticker"] == ticker]
    expected = earnings.upcoming(own, view.data.close.index, days=45)
    return pd.concat([own.assign(estimated=False), expected], ignore_index=True)


def _price_chart(view: View, ticker: str, bars: pd.DataFrame, close: pd.Series) -> None:
    span, lengths, show_range = _price_controls()
    # Averages use the full history, so they are complete from the window's first bar.
    averages = _moving_averages(bars["close"], lengths)
    shown = cut_to_span(bars, span)
    weekly = len(shown) > MAX_DAILY_BARS
    if weekly:
        shown = views.weekly_bars(shown)
    shown = shown.assign(drawdown=views.drawdown(shown["close"]))
    cone = views.spread_cone(close) if show_range else None
    marks = _filing_marks(view, ticker)
    fig = charts.price(
        shown,
        averages.reindex(shown.index),
        cone,
        marks,
        weekly,
        mode=view.mode,
        synthetic=view.data.synthetic,
    )
    chart(fig, "price", f"Candlestick chart of {ticker} with volume and drawdown", shown)
    _price_caption(close, show_range, marks is not None)


def _price_caption(close: pd.Series, show_range: bool, has_filings: bool) -> None:
    notes = []
    if show_range:
        notes.append(CONE_NOTE)
        inside, total = views.cone_coverage(close)
        if total >= 12:
            notes.append(
                f"In the past the price ended inside the 80% range {inside} of {total} times."
            )
    if has_filings:
        notes.append(FILING_NOTE)
    st.caption(" ".join(notes))


def _ranking_charts(view: View, ticker: str) -> None:
    """Where the stock ranks among all names, and how its risk fifth has behaved."""
    analysis = view.data.analysis
    percentiles = views.percentile_fingerprint(analysis.features, ticker)
    left, right = st.columns(2, gap="medium")
    with left:
        named = percentiles.rename({"dollar_vol_21": "daily dollar volume"})
        fig = charts.fingerprint(named, mode=view.mode, synthetic=view.data.synthetic)
        values = percentiles.rename("rank")
        chart(fig, "fingerprint", f"Where {ticker} sits among all names", values)
    with right:
        fifths = analysis.risk.by_fifth
        today = analysis.today_risk["risk_fifth"].get(ticker, pd.NA)
        fig = charts.risk_fifths(fifths, today, mode=view.mode, synthetic=view.data.synthetic)
        chart(fig, "fifths", "Share that fell 10% or more, by risk fifth", fifths)


def _similar_names(view: View, ticker: str) -> None:
    st.subheader("Moves most like it")
    nearest = view.data.closest(ticker, 6)
    if nearest.empty:
        st.caption("Not enough shared history.")
        return
    movers = view.table.loc[nearest.index, ["ret_63", "vol_63", "warnings"]]
    movers.insert(0, "correlation", nearest)
    table_of(movers)
    st.button(
        "Compare these",
        icon=":material/compare_arrows:",
        on_click=go_to,
        args=("Compare",),
        kwargs={"compare": [ticker, *nearest.index[:3]]},
    )
