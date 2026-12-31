"""Plain-language help: what the app is for and what each page shows."""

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


def intro(page: str) -> None:
    st.markdown(INTROS[page])


def start_here(view: View) -> None:
    """The three questions the app asks and today's short answer to each."""
    analysis = view.data.analysis
    jumps = analysis.jump
    lesson = (
        " In this online version the prices are simulated, so the results below show how it "
        "works, not what the real companies will do."
        if view.data.synthetic
        else ""
    )
    with st.expander("New here? Start with this", icon=":material/school:", expanded=True):
        st.markdown(
            "**Bounce Back Trading is a stock risk and opportunity profiler.** "
            "It never places trades."
            f"{lesson}\n\n"
            "This app trains models on past prices and asks three questions about each stock. "
            "Each model is tested on dates it has never seen, and the app says so when one "
            "fails.\n\n"
            "| Question | Can the models tell? | Where to look |\n"
            "|---|---|---|\n"
            f"| Will it move 5% or more in one day, about a week ahead? | {_jump_answer(jumps)} | "
            "**5% day** chance and warning |\n"
            f"| Will it swing a lot over the next month? | {_risk_answer(analysis.risk)} | "
            "**High volatility** warning |\n"
            f"| Will it beat the market next month? | {_return_answer(analysis)} | "
            "Models page |\n\n"
            '**A good way in:** open the Stock page, pick a name and read "What the models '
            'say". None of this tells you what to buy.'
        )


def _jump_answer(jumps) -> str:
    if jumps is None:
        return "Not tested: no earnings dates are loaded"
    if not jumps.reliable:
        return "Not proven, so a simple rule is used"
    return _hit_rates(jumps.summary["hit_rate"], jumps.chance)


def _risk_answer(risk) -> str:
    if not risk.reliable:
        return "Not proven, so a simple rule is used"
    return _hit_rates(risk.summary["hit_rate"], risk.chance)


def _hit_rates(rates: pd.Series, chance: float) -> str:
    """The model's flags next to guessing and to the best simple rule."""
    return (
        f"Yes: {rates['model']:.0%} of flagged stocks did, against {chance:.0%} by guessing "
        f"and {rates.drop('model').max():.0%} with the best simple rule"
    )


def _return_answer(analysis) -> str:
    if analysis.prob is not None:
        return "In past tests, yes"
    if analysis.report.has_edge:
        return "Barely, and not in a way to trust, so it is not used"
    return "No. No reliable edge was found"
