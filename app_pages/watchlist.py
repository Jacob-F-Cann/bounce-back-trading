"""Watchlist page: groups that move together, and what each name depends on."""

import pandas as pd
import streamlit as st

from app_pages.view import View
from stockrec import exposure
from ui import charts
from ui.components import Figure, chart, figures

LOOSER, STRICTER = 0.4, 0.6  # shown beside exposure.SAME_BET, because the line is a choice


def render(view: View) -> None:
    close = view.data.all_close
    watched = [ticker for ticker in view.watch if ticker in close]
    needed = list(dict.fromkeys([*watched, *view.data.yardsticks.values()]))
    returns = exposure.weekly_returns(close[[ticker for ticker in needed if ticker in close]])
    measured = list(exposure.with_enough_history(returns[watched]))
    if len(measured) < 2:
        st.info("Add at least two names with a year of prices to the watchlist in the sidebar.")
        return
    moves = exposure.overlapping_returns(close[measured])
    groups = exposure.group_names(moves)
    _bets(moves, groups)
    _groups_table(groups)
    _names_without_a_group(watched, groups)
    _dependence(view, returns, groups)


def _bets(moves: pd.DataFrame, groups: pd.DataFrame) -> None:
    figures(
        Figure("Names measured", f"{len(groups)}"),
        Figure(
            "Groups",
            f"{groups['group'].max()}",
            "Names that moved together, or in opposite directions, share a group. A name on its "
            "own counts as one.",
        ),
        Figure(
            "Works like",
            f"{exposure.separate_bets(moves):.0f} separate bets",
            "This many unrelated names would be as spread out, if each counted equally. It is "
            "lower than the number of groups, because groups are linked too.",
        ),
    )
    looser, stricter = (
        exposure.group_names(moves, line)["group"].max() for line in (LOOSER, STRICTER)
    )
    st.caption(
        f"Based on 5-day moves over up to {exposure.WEEKS} weeks. Names share a group when "
        f"their average correlation is about {exposure.SAME_BET} or more. That line is a choice: "
        f"at {LOOSER} there are {looser} groups, and at {STRICTER} there are {stricter}. "
        "The app does not know how much you own, so every name counts the same."
    )


def _groups_table(groups: pd.DataFrame) -> None:
    st.subheader("Names that move together")
    shared = groups.dropna(subset="link")
    if shared.empty:
        st.caption("No two names moved together closely enough.")
        return
    rows = []
    for _, members in shared.groupby("group"):
        together = members.index[members["link"] >= 0]
        against = members.index[members["link"] < 0]
        rows.append(
            {
                "Names": ", ".join(together),
                "Move the other way": ", ".join(against),
                "Average correlation": f"{members['link'].abs().mean():.2f}",
            }
        )
    st.table(
        pd.DataFrame(rows),
        hide_index=True,
        alt="Groups of watchlist names that move together, largest first",
    )


def _names_without_a_group(watched: list[str], groups: pd.DataFrame) -> None:
    if alone := list(groups.index[groups["link"].isna()]):
        st.markdown(f"**On their own:** {', '.join(alone)}. No group moved closely enough.")
    if short := [ticker for ticker in watched if ticker not in groups.index]:
        st.markdown(f"**Not measured:** {', '.join(short)}. Under a year of prices.")


def _dependence(view: View, returns: pd.DataFrame, groups: pd.DataFrame) -> None:
    st.subheader("What each name depends on")
    yardsticks = view.data.yardsticks
    table = exposure.sensitivities(returns, yardsticks)
    order = {ticker: i for i, ticker in enumerate(groups.sort_values("group", kind="stable").index)}
    table = table[table["ticker"].isin(order)]
    table = table.sort_values("ticker", key=lambda t: t.map(order), kind="stable")
    st.caption(_how_to_read(exposure.yardstick_returns(returns, yardsticks), yardsticks))
    chart(
        charts.dependence(table, mode=view.mode, synthetic=view.data.synthetic),
        "dependence",
        "How each watchlist name moved with the market, technology and other yardsticks",
        _values(table),
    )
    st.caption(
        "A link in the past two years is not a cause and can change. Blank does not mean no "
        "link, only that it could be chance. About 1 link in 100 would show by chance alone. "
        "Toronto names are measured in Canadian dollars."
    )
    if measuring := [ticker for ticker in order if ticker in yardsticks.values()]:
        st.caption(f"Not in the chart, because they are the measures: {', '.join(measuring)}.")
    if missing := [name for name, ticker in yardsticks.items() if ticker not in returns]:
        st.warning(f"No prices are loaded for: {', '.join(missing)}.")


def _values(table: pd.DataFrame) -> pd.DataFrame:
    """The chart's numbers, one row per name and measure."""
    names = {
        "ticker": "Name",
        "yardstick": "Measure",
        "per_point": "Move for each 1%",
        "low": "Lowest likely",
        "high": "Highest likely",
        "clear": "Clear link",
        "explained": "Share explained by all",
    }
    return table[list(names)].round(2).rename(columns=names).set_index("Name")


def _how_to_read(moves: pd.DataFrame, yardsticks: dict[str, str]) -> str:
    """Name each measure and the size of its usual week."""
    usual = moves.std()
    parts = [f"{name} ({yardsticks[name]}) {usual[name]:.1%}" for name in moves]
    return (
        f"A usual week: {', '.join(parts)}. Each is measured with the others held still. "
        "Tech is its return beyond the market's."
    )
