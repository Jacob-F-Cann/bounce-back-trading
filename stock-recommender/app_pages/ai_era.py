"""Cautions from the AI era: how the models have done on dates they never learned from."""

import pandas as pd
import streamlit as st

from app_pages.view import View
from stockrec import diagnostics
from ui.components import table_of
from ui.flags import FROTH

NAMES = {"jump": "5% day", "risk": "High volatility", "report": "Beats the market"}


# _jump_groups name -> how to say it in a sentence.
IN_WORDS = {
    "Frothy AI group": "frothy stocks in the AI group",
    "Other frothy stocks": "frothy stocks outside the AI group",
    "Other AI group": "stocks in the AI group that are not frothy",
    "All other stocks": "stocks that are neither frothy nor in the AI group",
}


def _jump_groups(view: View) -> dict[str, pd.Series]:
    """The AI-era test rows of the 5% day model, by kind of stock."""
    analysis = view.data.analysis
    frothy = analysis.ai_era_froth >= FROTH
    tickers = frothy.index.get_level_values("ticker")
    ai = pd.Series(tickers.isin(view.ai_group), index=frothy.index)
    return {
        "Frothy AI group": frothy & ai,
        "Other frothy stocks": frothy & ~ai,
        "Other AI group": ~frothy & ai,
        "All other stocks": ~frothy & ~ai,
    }


def _jump_table(view: View) -> pd.DataFrame:
    scored = view.data.analysis.ai_era["jump"].scored
    return diagnostics.said_and_happened(scored["model"], scored["jump"], _jump_groups(view))


def stock_note(view: View, ticker: str, row: pd.Series) -> None:
    """How often stocks like this one had a 5% day in the AI era, next to what the model said."""
    if "jump" not in view.data.analysis.ai_era:
        return
    ai = ticker in view.ai_group
    if row["frothy"]:
        group = "Frothy AI group" if ai else "Other frothy stocks"
    else:
        group = "Other AI group" if ai else "All other stocks"
    table = _jump_table(view)
    if group not in table.index:
        return
    said, happened = table.loc[group, ["predicted", "observed"]]
    st.info(
        f"**AI-era caution.** The model learned only from dates before {_era(view)}. Since then, "
        f"{IN_WORDS[group]} had a 5% day in {happened:.0%} of weeks, and the model said "
        f"{said:.0%} on average.",
        icon=":material/history:",
    )


def _era(view: View) -> str:
    return f"{pd.Timestamp(view.data.cfg.ai_era_from):%d %B %Y}"


def section(view: View) -> None:
    """Each model's skill before the AI era, which decides, and during it, which only warns."""
    analysis = view.data.analysis
    if not analysis.ai_era:
        return
    st.subheader("Do they still work in the AI era?")
    st.markdown(
        f"No model has learned from, or been judged on, anything after {_era(view)}. This is how "
        "the same models have done since. It is a caution and never counts towards a pass."
    )
    rows = {}
    for key, name in NAMES.items():
        if key in analysis.ai_era:
            before, since = getattr(analysis, key), analysis.ai_era[key]
            rows[name] = {
                "AUC before": before.summary.loc["model", "auc"],
                "AUC since": since.summary.loc["model", "auc"],
                "Dates before": before.n_test_dates,
                "Dates since": since.n_test_dates,
            }
    st.dataframe(
        pd.DataFrame(rows)
        .T.style.format("{:.3f}", subset=["AUC before", "AUC since"])
        .format("{:.0f}", subset=["Dates before", "Dates since"])
    )
    if "jump" in analysis.ai_era:
        st.markdown("**5% days since then, by kind of stock**")
        table_of(_jump_table(view))
