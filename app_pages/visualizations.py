"""Visualizations page: how each modelling approach works, on one made-up problem."""

from typing import NamedTuple

import pandas as pd
import streamlit as st

from app_pages import loading
from app_pages.view import View
from stockrec import model_search, search_summary, teaching
from stockrec.teaching import BLEND, BOOSTED, FOREST, LINEAR, NETWORK, TRUTH
from ui import charts, diagrams
from ui.components import Figure, chart, figures, pick

RESULTS = loading.ROOT / model_search.QUESTIONS["jump"].results
SIDE_BY_SIDE = "Side by side"
SLICE = 80  # the curve follows a stock that moves more than this percentage of stocks
APP_MISS = "points off the truth, on average"


class Approach(NamedTuple):
    idea: str
    good: str
    weak: str
    diagram: str
    step: tuple[str, str] | None = None  # what the slider counts, one and many
    faint: str = ""  # what the curve's faint lines are


APPROACHES = {
    LINEAR: Approach(
        "Gives each input a weight, adds them up and turns the total into a chance.",
        "Simple, fast and easy to explain. Hard to fool with noise.",
        "It can only tilt. It cannot learn that the chance jumps in the last few days before a "
        "report, so it smears that jump over the whole month.",
        diagrams.LINEAR,
    ),
    BOOSTED: Approach(
        "Builds small trees one after another. Each new tree fixes some of what the trees before "
        "it still got wrong.",
        "Finds sudden jumps and combinations of inputs. The best single approach in this project, "
        "and the one the app uses for 5% days.",
        "With too many trees it starts to learn noise. Compare 60 trees with 150 below.",
        diagrams.BOOSTED,
        ("tree", "trees"),
        "Faint lines: the other stages",
    ),
    FOREST: Approach(
        "Grows many trees separately, each on a random sample of the stocks, and averages them.",
        "Hard to get wrong. Each tree is noisy, but their errors cancel out.",
        "No tree learns from the others' mistakes, so it usually ends just behind boosting.",
        diagrams.FOREST,
        ("tree", "trees"),
        "Faint lines: single trees",
    ),
    NETWORK: Approach(
        "Passes the inputs through layers of small units. Training adjusts every connection a "
        "little at a time, over many passes.",
        "Can learn any smooth shape, and makes different mistakes from trees, which helps a blend.",
        "Needs the most tuning. It rounds off sharp edges, such as the jump before a report.",
        diagrams.NETWORK,
        ("pass over the data", "passes over the data"),
        "Faint lines: the other stages",
    ),
    BLEND: Approach(
        "Asks several finished models and averages their answers.",
        "Different models make different mistakes, and averaging cancels some of them. The best "
        "score in this project.",
        "Slower and harder to explain, for a gain that is often small.",
        diagrams.BLEND,
        faint="Faint lines: the three models it averages",
    ),
}
GROUP_LABELS = {
    "timing": "Days to and since reports",
    "peers": "What similar stocks did",
    "gaps": "Overnight gaps, daily range",
    "reports": "Reactions to past reports",
    "crowd": "How alike all stocks move",
    "sizes": "Volatility as a size",
    "moves": "Past 5% days",
    "spy": "How stormy SPY is",
    "volume": "Unusual volume",
}

lesson = st.cache_data(teaching.make_lesson, show_spinner="Teaching the models...")


def render(view: View) -> None:
    chosen = pick("Approach", [SIDE_BY_SIDE, *APPROACHES], SIDE_BY_SIDE, "approach")
    st.markdown(
        "**The example:** how likely is a 5% day next week, given how much a stock usually moves "
        "and how soon it reports earnings? The stocks are made up, so the true answer is known."
    )
    if chosen == SIDE_BY_SIDE:
        _side_by_side(view.mode)
    else:
        _one_approach(chosen, view.mode)


def _side_by_side(mode: str) -> None:
    learned = lesson()
    maps = {TRUTH: learned.truth} | {name: learned.final(name) for name in APPROACHES}
    chart(
        charts.learned_maps(pd.concat(maps), mode=mode, synthetic=True),
        "learned_maps",
        "Trees and networks find the jump in the last days before a report; the linear model "
        "spreads it out",
        _misses(learned),
    )
    st.caption("An approach is wrong where its map differs from the truth.")
    st.subheader("How they scored on real stocks")
    results = model_search.read_results(RESULTS)
    tries = search_summary.tries(results)
    app_score = search_summary.app_score(results)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        chart(
            charts.search_tries(tries, app_score, mode=mode),
            "search_tries",
            f"Best score by approach: the blend leads with {tries['auc'].max():.4f}, against "
            f"{app_score:.4f} for the app's model",
            tries.groupby(level="approach")["auc"].agg(tries="size", best="max", median="median"),
        )
    with right:
        gains = search_summary.group_gains(results).rename(GROUP_LABELS)
        chart(
            charts.input_gains(gains, mode=mode),
            "input_gains",
            f"{gains.index[0]} added most, {gains.iloc[0]:+.4f}",
        )
    _score_note()


def _misses(learned: teaching.Lesson) -> pd.DataFrame:
    """How far each finished approach is from the truth, in points."""
    misses = {name: _miss(learned.final(name), learned.truth) for name in APPROACHES}
    return pd.DataFrame({APP_MISS: pd.Series(misses).round(1)})


def _miss(learned: pd.DataFrame, truth: pd.DataFrame) -> float:
    return 100 * (learned - truth).abs().mean().mean()


def _score_note() -> None:
    st.caption(
        "These two charts use real prices from 2006 to 2017, whatever prices the rest of the app "
        "shows. AUC: 0.5 is guessing and 1.0 is perfect. The best of many tries looks better than "
        "it is. No new model here is proven on later years, so the app does not use them."
    )


def _one_approach(name: str, mode: str) -> None:
    about, learned = APPROACHES[name], lesson()
    st.markdown(f"#### {name}\n{about.idea}")
    good, weak = st.columns(2, gap="medium")
    good.markdown(f":material/thumb_up: **Good at:** {about.good}")
    weak.markdown(f":material/warning: **Watch out:** {about.weak}")
    _diagrams(name, about, learned)

    st.subheader("What it learned")
    stages = learned.stages[name]
    stage, label = list(stages)[-1], name
    if about.step:
        one, many = about.step
        question = f"Drag to watch it learn: number of {many}"
        stage = st.select_slider(question, list(stages), value=stage, key=f"stage_{name}")
        label = f"After {stage} {one if stage == 1 else many}"
    miss = _miss(stages[stage], learned.truth)
    left, right = st.columns(2, gap="medium")
    with left:
        subtitle = f"{miss:.1f} {APP_MISS}."
        chart(
            charts.learned_map(stages[stage], label, subtitle, mode=mode, synthetic=True),
            "learned_map",
            f"{label}: the chance learned for every kind of stock, {miss:.1f} {APP_MISS}",
        )
    with right:
        curves = _curves(name, stage, label, learned)
        chart(
            charts.learned_curve(
                curves, label, "One lively stock", about.faint, mode=mode, synthetic=True
            ),
            "learned_curve",
            f"Chance as a report gets closer, for {label} against the truth",
            curves[[label, TRUTH]],
        )
    st.caption(f"The curve follows a stock that usually moves more than {SLICE}% of the others.")
    _real_result(name)


def _diagrams(name: str, about: Approach, learned: teaching.Lesson) -> None:
    st.subheader("How it reaches an answer")
    if name not in (BOOSTED, FOREST):
        st.mermaid_chart(about.diagram, alt=f"{name}: {about.idea}")
        return
    st.markdown("**One small tree** asks yes or no questions:")
    st.mermaid_chart(
        diagrams.tree(learned.small_tree),
        alt="A tree that first asks whether a report is close, then how much the stock moves",
    )
    st.markdown("**Many trees** make the model:")
    st.mermaid_chart(about.diagram, alt=f"{name}: {about.idea}")


def _curves(name: str, stage: int, label: str, learned: teaching.Lesson) -> pd.DataFrame:
    """One row of each map: the chosen stage, the truth, and what to draw faintly behind."""
    if name == FOREST:
        faint = {f"Tree {i}": tree for i, tree in enumerate(learned.single_trees, start=1)}
    elif name == BLEND:
        faint = {member: learned.final(member) for member in (BOOSTED, FOREST, NETWORK)}
    else:
        others = learned.stages[name].items()
        faint = {f"Stage {count}": table for count, table in others if count != stage}
    maps = faint | {TRUTH: learned.truth, label: learned.stages[name][stage]}
    return pd.DataFrame({key: table.loc[SLICE] for key, table in maps.items()})


def _real_result(name: str) -> None:
    results = model_search.read_results(RESULTS)
    own = search_summary.tries(results)["auc"].loc[name]
    app_score = search_summary.app_score(results)
    st.subheader("How it scored on real stocks")
    figures(
        Figure("Best AUC", f"{own.max():.4f}", "0.5 is guessing, 1.0 is perfect."),
        Figure("App's model now", f"{app_score:.4f}", "Boosted trees on eight inputs."),
        Figure("Versions tried", f"{len(own)}"),
        key="approach",
    )
    st.caption(
        "Scored on real prices from 2006 to 2017. The best of many tries looks better than it is, "
        "and none of the new versions is proven on later years, so the app does not use them."
    )
