"""Evidence page: the three verdicts, out-of-sample charts, caveats and full reports."""

import streamlit as st

from app_pages import ai_era, range_test
from app_pages.view import View
from stockrec import evaluate, jump, risk
from ui import charts
from ui.components import chart

CHECK_NAMES = {
    "enough_dates": "Enough test dates",
    "ic_significant": "Ranking skill is clearly above zero",
    "beats_baselines": "Beats momentum and the screen",
    "positive_net": "Top picks gain after trading costs",
    "beats_vol_63": "Beats 3-month volatility",
    "beats_vol_252": "Beats 1-year volatility",
    "drops_more": "Flagged names fall 10% more often",
    "beats_hand2": "Beats volatility + earnings date",
    "beats_hand3": "Beats volatility + 2x earnings date",
    "beats_hand_max": "Beats the bigger of the two",
}
# Scorer column: chart label, in the order drawn.
RISK_SCORERS = {"model": "Model", "vol_63": "3-month volatility", "vol_252": "1-year volatility"}
JUMP_SCORERS = {
    "model": "Model",
    "hand2": "Volatility + earnings date",
    "hand3": "Volatility + 2x earnings date",
    "hand_max": "Bigger of the two",
    "vol_63": "3-month volatility",
}
CAVEATS = """**Read with care**
- Survivorship: the names are today's list, so failed companies are missing. The further back a \
test goes, the more this flatters it, above all for risky stocks.
- With hundreds of test dates, even a tiny gain passes. Look at the size of the gain, not only \
the verdict.
- The volatility model failed an earlier test on 65 stocks, 2021 to 2026. This test shares 2021 \
and 2022 with it.
- Today's models learned nothing from the AI era.
- The AI group was picked with hindsight."""
HELD_BACK = (
    "It passed, narrowly, but the app does not use it. It favours volatile stocks, and on a list "
    "of companies that all survived, those probably look better than they were."
)


def render(view: View) -> None:
    _verdicts(view)
    st.caption("All results are historical and out of sample. None of them is a promise.")
    if view.data.scores_saved_on:
        st.caption(
            f"The models' scores on past dates were saved on {view.data.scores_saved_on}. "
            "The verdicts are worked out from them and the current prices."
        )
    _ranking_history(view)
    _hit_rates(view)
    range_test.section(view.mode)
    ai_era.section(view)
    with st.container(key="card_caveats"):
        st.markdown(CAVEATS)
    _full_reports(view)


def _verdicts(view: View) -> None:
    analysis = view.data.analysis
    returns_box, volatility_box, jump_box = st.columns(3, gap="medium")
    with returns_box:
        _returns_verdict(analysis)
    with volatility_box:
        _volatility_verdict(analysis.risk)
    with jump_box:
        _jump_verdict(analysis.jump)


def _verdict_card(key: str, title: str, passed: bool, label: str, summary: str, checks) -> None:
    with st.container(key=f"card_{key}", height="stretch"):
        st.markdown(f"#### {title}")
        if passed:
            st.badge(label, color="blue", icon=":material/check_circle:")
        else:
            st.badge(label, color="orange", icon=":material/cancel:")
        st.markdown(summary)
        st.markdown("  \n".join(_check_line(name, ok) for name, ok in checks))


def _check_line(name: str, ok: bool) -> str:
    result = ":blue[**pass**]" if ok else ":orange[**FAIL**]"
    return f"{result} {CHECK_NAMES.get(name, name)}"


def _returns_verdict(analysis) -> None:
    report, used = analysis.report, analysis.prob is not None
    if report.has_edge and not used:
        label, answer = "PASSED, NOT TRUSTED", HELD_BACK
    elif used:
        label, answer = "EDGE DETECTED (historical)", "In tests, yes."
    else:
        label, answer = "NO EDGE", "In tests, it has not shown that it can."
    question = "Can the model rank which stocks will beat the market over the next month?"
    summary = f"{question} {answer}"
    checks = report.checks.items()
    _verdict_card("returns", "Returns", used, label, summary, checks)


def _volatility_verdict(fit) -> None:
    if fit.reliable:
        label, answer = "RISK MODEL PASSES", "Yes, better than past volatility alone."
    else:
        label = "NOT PROVEN"
        answer = "Not better than a simple rule, so warnings use 3-month volatility."
    summary = f"Can it say which stocks will swing most over the next month? {answer}"
    _verdict_card("risk", "Volatility", fit.reliable, label, summary, fit.checks.items())


def _jump_wording(jumps) -> tuple[str, str]:
    """(badge label, answer) for the 5% day model; `jumps` is None without earnings dates."""
    if jumps is None:
        return "NOT TESTED", "No earnings dates are loaded."
    if jumps.reliable:
        return "JUMP MODEL PASSES", "Yes. The gain over simple rules is consistent but small."
    return "NOT PROVEN", "Not proven, so warnings use volatility and the filing calendar."


def _jump_verdict(jumps) -> None:
    label, answer = _jump_wording(jumps)
    passed = jumps is not None and jumps.reliable
    summary = f"Can it say which stocks will have a 5% day next week, up or down? {answer}"
    checks = jumps.checks.items() if jumps else []
    _verdict_card("jump", "5% days", passed, label, summary, checks)


def _ranking_history(view: View) -> None:
    by_date = view.data.analysis.report.by_date
    fig = charts.ic_history(by_date, mode=view.mode, synthetic=view.data.synthetic)
    chart(fig, "ic", "Rank correlation by test date", by_date)


def _hit_rates(view: View) -> None:
    """How often flagged names did what the warning says, against chance."""
    left, right = st.columns(2, gap="medium")
    with left:
        _volatility_hit_rates(view)
    if view.data.analysis.jump is not None:
        with right:
            _jump_hit_rates(view)


def _volatility_hit_rates(view: View) -> None:
    fit = view.data.analysis.risk
    rates = fit.summary["hit_rate"].rename(RISK_SCORERS)
    fig = charts.hit_rates(
        rates,
        fit.chance,
        "Volatility: hit rate",
        "Flagged names that then swung most.",
        mode=view.mode,
        synthetic=view.data.synthetic,
    )
    chart(fig, "risk_hits", "Volatility hit rates against chance", rates)


def _jump_hit_rates(view: View) -> None:
    jumps = view.data.analysis.jump
    rates = jumps.summary["hit_rate"].reindex(list(JUMP_SCORERS)).rename(JUMP_SCORERS)
    fig = charts.hit_rates(
        rates,
        jumps.chance,
        "5% days: hit rate",
        "Flagged names that had one within a week.",
        mode=view.mode,
        synthetic=view.data.synthetic,
    )
    chart(fig, "jump_hits", "5 percent day hit rates against chance", rates)
    rest = jumps.summary.loc[jumps.scorer, "rest_rate"]
    st.caption(
        f"Among the stocks not flagged, {rest:.0%} had one. The model's gain over "
        "simple rules is consistent but small."
    )


def _full_reports(view: View) -> None:
    analysis, cfg = view.data.analysis, view.data.cfg
    source = analysis.source
    with st.expander("Full return report"):
        st.markdown(evaluate.format_report(analysis.report, cfg, source))
    with st.expander("Full volatility report"):
        st.markdown(risk.format_risk(analysis.risk, cfg, source))
    if analysis.jump is not None:
        with st.expander("Full 5% day report"):
            st.markdown(jump.format_jump(analysis.jump, cfg, source))
