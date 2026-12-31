"""SHAP charts: what drives each model overall, in pairs and for one stock."""

import streamlit as st

from app_pages import loading
from app_pages.view import View
from stockrec import explain, views
from stockrec.config import FEATURE_NAMES, JUMP_FEATURE_NAMES
from ui import charts
from ui.components import chart, pick

INPUT_NAMES = FEATURE_NAMES | JUMP_FEATURE_NAMES
# Analysis.explainable key -> the model's name in the app.
MODEL_NAMES = {"jump": "5% day", "risk": "High volatility", "report": "Beats the market"}
BEESWARM_ROWS = 600  # more dots hide each other
PAST, TODAY = "Past dates", "Today"


def explanation_of(view: View, model: str) -> explain.Explanation:
    return loading.explanation(view.data.source, view.data.tickers, model)


def in_use(view: View, model: str) -> bool:
    """Whether the app uses this model's scores today."""
    analysis = view.data.analysis
    if model == "report":
        return analysis.prob is not None
    report = getattr(analysis, model)
    return report is not None and report.reliable


def beeswarm(view: View, model: str) -> None:
    """Every input's effect on many stocks at once."""
    explanation = explanation_of(view, model)
    if not in_use(view, model):
        st.warning("The app does not use this model. The charts show what it learned, not advice.")
    when = pick("Show", [PAST, TODAY], PAST, "shap_when")
    part = explanation.today if when == TODAY else explanation.past
    values, inputs = part.values.iloc[:BEESWARM_ROWS], part.inputs.iloc[:BEESWARM_ROWS]
    dots = "One dot per stock, today." if when == TODAY else "One dot per stock and past date."
    fig = charts.shap_beeswarm(
        values, inputs, INPUT_NAMES, dots, mode=view.mode, synthetic=view.data.synthetic
    )
    average = part.values.abs().mean().sort_values(ascending=False)
    table = average.rename(INPUT_NAMES).rename("average effect")
    chart(fig, "beeswarm", f"SHAP values by input; the strongest is {table.index[0]}", table)
    st.caption(
        "SHAP explains the model, not the market: an input can matter to the model without "
        "causing anything."
    )


def related_inputs(view: View, model: str) -> None:
    """A scatterplot for each pair of inputs that changes each other's effect."""
    explanation = explanation_of(view, model)
    st.subheader("Inputs that work together")
    if not explanation.interactions.to_numpy().any():
        st.caption(
            "None. This model is a weighted sum, so each input has the same effect whatever the "
            "others are. The 5% day model can combine inputs."
        )
        return
    pairs = explain.related_inputs(explanation)
    if not pairs:
        st.caption("No pair of inputs changes each other's effect enough to show.")
        return
    st.caption(
        "Each dot is a stock on a past date. If blue and orange dots sit at different heights "
        "above the same point, the two inputs work together."
    )
    boxes = st.columns(2, gap="medium") * 2
    for box, (first, partner) in zip(boxes, pairs, strict=False):
        with box:
            fig = charts.shap_scatter(
                explanation.past.values[first],
                explanation.past.inputs[first],
                explanation.past.inputs[partner],
                INPUT_NAMES[first],
                INPUT_NAMES[partner],
                mode=view.mode,
                synthetic=view.data.synthetic,
            )
            alt = f"Effect of {INPUT_NAMES[first]}, coloured by {INPUT_NAMES[partner]}"
            chart(fig, f"pair_{first}_{partner}", alt)


def waterfall(view: View, ticker: str, key: str, model: str | None = None) -> None:
    """How one stock's chance is built up. Without `model`, the viewer picks one in use."""
    if model is None:
        usable = {MODEL_NAMES[name]: name for name in MODEL_NAMES if in_use(view, name)}
        if not usable:
            return
        model = usable[pick("Explain", list(usable), next(iter(usable)), key)]
    explanation = explanation_of(view, model)
    values = explanation.today.values
    if ticker in view.prices_only:
        st.caption(f"{ticker} is not among the stocks the models were tested on.")
        return
    if ticker not in values.index:
        st.caption(f"The model did not score {ticker} today: some of its inputs are missing.")
        return
    contributions = values.loc[ticker].rename(INPUT_NAMES)
    steps = views.probability_steps(explanation.baseline, contributions)
    fig = charts.shap_waterfall(
        steps, f"{ticker}: {MODEL_NAMES[model]}", mode=view.mode, synthetic=view.data.synthetic
    )
    alt = f"What moves {ticker}'s chance; most of all, {steps.index[0]}"
    chart(fig, f"waterfall_{key}", alt)
    st.caption(
        "Numbers are percentage points. The start is the model's average score. It can sit below "
        "the typical chance, because a few stocks with very high chances pull that up."
    )
