"""The price range test on the Evidence page. It shows saved results and makes no forecast."""

import pandas as pd
import streamlit as st

from app_pages import loading
from stockrec import range_search
from ui import charts
from ui.components import Figure, chart, figures

RESULTS = loading.ROOT / range_search.RESULTS
WINDOWS = {5: "One week ahead", 21: "One month ahead"}
THIRDS = {"calm": "Calm stocks", "middle": "In between", "volatile": "Volatile stocks"}
RULE, MODEL = "Today's simple rule", "Regression"


def section(mode: str) -> None:
    results = range_search.read_results(RESULTS)
    summaries = {horizon: results.loc[horizon, "own"] for horizon in range_search.HORIZONS}
    chosen = range_search.choose(summaries)
    marks = {h: range_search.marks(table, chosen) for h, table in summaries.items()}
    passed = all(ok for each in marks.values() for ok in each.values())

    st.subheader("Can it say how far a price may move?")
    if passed:
        st.badge("PASSES ON 2006 TO 2017", color="blue", icon=":material/check_circle:")
    else:
        st.badge("NOT PROVEN", color="orange", icon=":material/cancel:")
    st.markdown(
        "The Stock page draws a typical range from a simple rule: 3-month volatility and a bell "
        "curve. Eight learned models tried to beat it. The simplest of the best was a "
        f"**regression**. {_verdict(marks)}"
    )
    figures(*_figures(summaries, chosen), key="ranges")
    for column, (horizon, window) in zip(st.columns(2, gap="medium"), WINDOWS.items(), strict=True):
        with column:
            _shares(summaries[horizon], chosen, horizon, window, mode)
    st.caption(
        "Real prices from 2006 to 2017, whatever prices the rest of the app shows. The rule's "
        "range is a little too narrow for calm stocks and too wide for volatile ones. "
        "Rules and full results: docs/PRICE_RANGES.md."
    )


def _verdict(marks: dict[int, dict[str, bool]]) -> str:
    failed = [
        f"{mark} ({WINDOWS[horizon].lower()})"
        for horizon, each in marks.items()
        for mark, ok in each.items()
        if not ok
    ]
    if not failed:
        return "It passed every mark, but only on the years used to choose it."
    total = sum(map(len, marks.values()))
    return (
        f"It passed {total - len(failed)} of {total} marks and failed: {', '.join(failed)}. "
        "It had to pass them all, so the app does not use it."
    )


def _figures(summaries: dict[int, pd.DataFrame], chosen: str) -> list[Figure]:
    out = []
    for horizon, table in summaries.items():
        gain = 1 - table.loc[chosen, "loss"] / table.loc["rule", "loss"]
        held = table.loc[chosen, "held_80"]
        when = "week" if horizon == 5 else "month"
        out += [
            Figure(f"Lower loss, {when}", f"{gain:.1%}", "Against the simple rule."),
            Figure(f"80% held, {when}", f"{held:.1%}", "How often the 80% range held."),
        ]
    return out


def _shares(table: pd.DataFrame, chosen: str, horizon: int, window: str, mode: str) -> None:
    names = {"rule": RULE, chosen: MODEL}
    shares = table.loc[list(names), list(THIRDS)].T.rename(index=THIRDS, columns=names)
    chart(
        charts.range_shares(shares, 0.80, window, mode=mode),
        f"range_shares_{horizon}",
        f"{window}: the regression's 80% range held {shares[MODEL].min():.0%} to "
        f"{shares[MODEL].max():.0%} by group, the rule's {shares[RULE].min():.0%} to "
        f"{shares[RULE].max():.0%}",
        shares,
    )
