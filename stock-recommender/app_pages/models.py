"""Models page: ROC, precision-recall, calibration and SHAP charts for each model."""

from typing import NamedTuple

import streamlit as st

from app_pages.view import View
from stockrec import diagnostics
from stockrec.config import JUMP_FEATURE_NAMES
from ui import charts
from ui.components import Figure, chart, figures, pick


class ModelInfo(NamedTuple):
    report: str  # attribute of Analysis that holds the finished test
    target: str  # outcome column of report.scored
    question: str
    method: str
    scorers: dict[str, str]  # scorer column -> legend label, the model first


MODELS = {
    "5% day": ModelInfo(
        "jump",
        "jump",
        "Will a stock move 5% or more, up or down, in one day about a week ahead?",
        "Gradient-boosted trees on eight inputs: volatility, recent moves and earnings dates.",
        {
            "model": "Model",
            "hand2": "Volatility + earnings date",
            "hand3": "Volatility + 2x earnings date",
            "hand_max": "Bigger of the two",
            "vol_63": "3-month volatility",
        },
    ),
    "High volatility": ModelInfo(
        "risk",
        "high_vol",
        "Will a stock be among the fifth that swing most over the next month?",
        "Logistic regression on four measures of recent volatility.",
        {"model": "Model", "vol_63": "3-month volatility", "vol_252": "1-year volatility"},
    ),
    "Beats the market": ModelInfo(
        "report",
        "beat",
        "Will a stock beat the benchmark over the next month?",
        "Logistic regression on eleven price and volume measures.",
        {"model": "Model", "momentum": "Past-year return", "screen": "Screener formula"},
    ),
}
GLOSSARY = """
- **Hit:** a case where the thing being predicted really happened.
- **ROC curve:** as more stocks are flagged, how many hits are caught against how many false \
alarms are raised. **AUC** sums it up: 0.5 is guessing and 1.0 is perfect.
- **Precision-recall curve:** of the stocks flagged, how many were right (precision), against how \
many of all the hits were caught (recall). It is the better guide when hits are rare.
- **Calibration:** whether the stated chances can be taken at face value.
- **SHAP:** how much each input pushed a stock's chance up or down.
- **Simple rules:** formulas with no machine learning. A model is only worth having if it beats \
them.
"""


def render(view: View) -> None:
    chosen = pick("Model", list(MODELS), "5% day", "model")
    info = MODELS[chosen]
    report = getattr(view.data.analysis, info.report)
    st.markdown(f"**{info.question}** {info.method}")
    if report is None:
        st.info("Not tested, because no earnings dates are loaded.")
        return
    if report.scored.empty:
        st.info("No test results yet.")
        return
    _headline_figures(info, report)
    _curves(view, info, report)
    _calibration(view, info, report)
    if chosen == "5% day":
        _drivers(view)
    with st.expander("What do these charts mean?", icon=":material/help:"):
        st.markdown(GLOSSARY)


def _headline_figures(info: ModelInfo, report) -> None:
    auc = report.summary["auc"]
    rivals = auc[[scorer for scorer in info.scorers if scorer != "model"]]
    dates = report.by_date.index
    figures(
        Figure("Model AUC", f"{auc['model']:.3f}", "0.5 is guessing, 1.0 is perfect."),
        Figure("Best simple rule", f"{rivals.max():.3f}", info.scorers[rivals.idxmax()]),
        Figure(
            "Typical rate",
            f"{report.scored[info.target].mean():.0%}",
            "How often it happens to any stock.",
        ),
        Figure(
            "Test dates", f"{report.n_test_dates}", f"{dates[0]:%d %b %Y} to {dates[-1]:%d %b %Y}"
        ),
    )
    st.caption("Every number here comes from dates the model had not seen when it made the call.")


def _curves(view: View, info: ModelInfo, report) -> None:
    sweep = diagnostics.threshold_sweep(report.scored, info.target, list(info.scorers))
    auc = report.summary["auc"]
    with_auc = {name: f"{label} ({auc[name]:.3f})" for name, label in info.scorers.items()}
    chance = report.scored[info.target].mean()
    look = {"mode": view.mode, "synthetic": view.data.synthetic}
    left, right = st.columns(2, gap="medium")
    with left:
        fig = charts.roc(sweep, with_auc, **look)
        chart(fig, "roc", f"ROC curves; the model's AUC is {auc['model']:.3f}")
    with right:
        fig = charts.precision_recall(sweep, chance, info.scorers, **look)
        right_share = sweep.loc[("model", charts.FLAGGED_SHARE), "precision"]
        chart(
            fig, "pr", f"Precision-recall curves; {right_share:.0%} of the model's flags are right"
        )
    st.caption(
        f"Dots mark the {charts.FLAGGED_SHARE:.0%} of stocks the app would warn about. The ROC "
        "legend gives each AUC, averaged over test dates."
    )


def _calibration(view: View, info: ModelInfo, report) -> None:
    table = diagnostics.calibration(report.scored["model"], report.scored[info.target])
    fig = charts.calibration(table, mode=view.mode, synthetic=view.data.synthetic)
    chart(fig, "calibration", "How often each stated chance came true", table)


def _drivers(view: View) -> None:
    drivers = view.data.analysis.jump_drivers
    if drivers is None:
        st.caption("No SHAP chart: the model did not pass its test, so it is not used today.")
        return
    fig = charts.shap_summary(
        drivers.contributions,
        drivers.ranks,
        JUMP_FEATURE_NAMES,
        mode=view.mode,
        synthetic=view.data.synthetic,
    )
    average = drivers.contributions.abs().mean().sort_values(ascending=False)
    main = JUMP_FEATURE_NAMES[average.index[0]]
    values = average.rename(JUMP_FEATURE_NAMES).rename("average effect")
    chart(fig, "shap", f"SHAP values by input; the strongest is {main}", values)
    st.caption(
        "SHAP explains the model, not the market: an input can matter to the model without "
        "causing anything."
    )
