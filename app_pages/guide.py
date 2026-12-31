"""Plain-language help: what the app is for and what each page shows."""

from typing import NamedTuple

import pandas as pd
import streamlit as st

from app_pages.view import View

INTROS = {
    "Today": "What stands out in your watchlist on the last price date. Facts, not forecasts.",
    "Watchlist": "How many separate bets your watchlist holds, and what each name depends on. "
    "It describes the past, not the future.",
    "Market": "What prices have done lately, across every stock in the list.",
    "Screener": "Every stock, ranked by a simple formula. Use it to narrow the list, "
    "not as a forecast.",
    "Stock": "One stock in detail: what the models say about it, and how it has traded.",
    "Compare": "Up to four stocks side by side, and which others move with them.",
    "Valuation": "What a share would be worth if your assumptions came true, and what the price "
    "assumes. Arithmetic, not a forecast.",
    "Models": "How the models work and how good they are, with the standard machine learning "
    "charts.",
    "Visualizations": "How each modelling approach works, shown on one simple made-up example.",
    "Evidence": "The pass or fail verdict on each model, with the checks behind it.",
    "Equations": "The formula and the assumptions behind every number in the app.",
}


def intro(page: str, explain: bool) -> None:
    st.header(page)
    if explain:
        st.caption(INTROS[page])


class Answer(NamedTuple):
    """What the tests say about one question."""

    verdict: str
    colour: str  # of the badge
    detail: str


def answers(analysis) -> dict[str, Answer]:
    """The three questions the app asks, with what the tests say about each."""
    return {
        "A 5% day, about a week ahead?": _jump_answer(analysis.jump),
        "A volatile month ahead?": _risk_answer(analysis.risk),
        "Ahead of the market next month?": _return_answer(analysis),
    }


def start_here(view: View) -> None:
    """The three questions the app asks and today's short answer to each."""
    simulated = (
        " In this online version the prices are simulated, so the answers show how it works, not "
        "what the real companies will do."
        if view.data.synthetic
        else ""
    )
    with st.expander("New here? Start with this", icon=":material/school:", expanded=True):
        st.markdown(
            "**Bounce Back Trading is a stock risk and opportunity profiler.** It trains models "
            "on past prices, asks three questions about each stock, and says so when a model "
            f"fails on dates it has never seen. It never places trades.{simulated}"
        )
        with st.container(key="questions"):
            for question, answer in answers(view.data.analysis).items():
                _question(question, answer)
        st.caption(
            '**A good way in:** open the Stock page, pick a name and read "What the models say". '
            "None of this tells you what to buy."
        )


def _question(question: str, answer: Answer) -> None:
    with st.container(key=f"card_{question}"):
        st.markdown(f"**{question}** :{answer.colour}-badge[{answer.verdict}]")
        st.caption(answer.detail)


def _jump_answer(jumps) -> Answer:
    if jumps is None:
        return Answer("Not tested", "gray", "No earnings dates are loaded.")
    if not jumps.reliable:
        return Answer("Not proven", "orange", "A simple rule gives the 5% day warning.")
    return Answer("Yes", "blue", _hit_rates(jumps.summary["hit_rate"], jumps.chance))


def _risk_answer(risk) -> Answer:
    if not risk.reliable:
        return Answer("Not proven", "orange", "A simple rule gives the high volatility warning.")
    return Answer("Yes", "blue", _hit_rates(risk.summary["hit_rate"], risk.chance))


def _hit_rates(rates: pd.Series, chance: float) -> str:
    """The model's flags next to guessing and to the best simple rule."""
    return (
        f"{rates['model']:.0%} of flagged stocks did, against {chance:.0%} by guessing and "
        f"{rates.drop('model').max():.0%} with the best simple rule."
    )


def _return_answer(analysis) -> Answer:
    if analysis.prob is not None:
        return Answer("Yes", "blue", "In past tests. The Models page shows how well.")
    if analysis.report.has_edge:
        return Answer("Barely", "orange", "Not in a way to trust, so the app does not use it.")
    return Answer("No", "orange", "No reliable edge was found. The Models page shows the tests.")
