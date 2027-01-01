"""Visualizations page: how each modelling approach works, on one made-up problem."""

from collections.abc import Callable
from typing import NamedTuple

import pandas as pd
import streamlit as st

from app_pages import loading
from app_pages.view import View
from stockrec import model_search, search_summary, teaching
from stockrec.teaching import BLEND, BOOSTED, FOREST, LINEAR, NETWORK, TRUTH
from ui import charts, diagrams
from ui.components import Figure, chart, figures, pick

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


class Search(NamedTuple):
    """How the page shows one of the two model searches."""

    question: str  # a name in model_search.QUESTIONS
    asks: str
    app_model: str
    lowest: float  # where the chart of scores starts
    gains: Callable[[pd.DataFrame], pd.Series]
    gains_model: str  # what the new inputs were added to
    gain_labels: dict[str, str]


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

SEARCHES = {
    "5% day": Search(
        "jump",
        "Will a stock move more than 5% in one day next week?",
        "Boosted trees on eight inputs.",
        0.8,
        search_summary.group_gains,
        "the best boosted trees",
        GROUP_LABELS,
    ),
    "High volatility": Search(
        "volatility",
        "Will a stock be among the fifth that swing most over the next month?",
        "A linear model on four inputs.",
        0.87,
        search_summary.volatility_gains,
        "the app's model",
        {
            "timing": "Days to and since reports",
            "expected": "Report jumps kept apart",
            "nine": "Nine groups of inputs",
            "ten": "All of these together",
        },
    ),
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
    search = _pick_search()
    results, tries, app_score = _scores(search)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        chart(
            charts.search_tries(tries, app_score, search.lowest, mode=mode),
            "search_tries",
            f"Best score by approach: the blend leads with {tries['auc'].max():.4f}, against "
            f"{app_score:.4f} for the app's model",
            tries.groupby(level="approach")["auc"].agg(tries="size", best="max", median="median"),
        )
    with right:
        gains = search.gains(results).rename(search.gain_labels)
        chart(
            charts.input_gains(gains, search.gains_model, mode=mode),
            "input_gains",
            f"{gains.index[0]} added most, {gains.iloc[0]:+.4f}",
        )
    _score_note()


def _pick_search() -> Search:
    search = SEARCHES[pick("Warning", list(SEARCHES), next(iter(SEARCHES)), "searched")]
    st.markdown(f"**The question:** {search.asks}")
    return search


def _scores(search: Search) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """The search's results, its tries by approach, and the score of the app's model."""
    path = loading.ROOT / model_search.QUESTIONS[search.question].results
    results = model_search.read_results(path)
    tries = search_summary.tries(results, search.question)
    return results, tries, search_summary.app_score(results, search.question)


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
    st.subheader("How it scored on real stocks")
    search = _pick_search()
    _, tries, app_score = _scores(search)
    own = tries["auc"].loc[name]
    figures(
        Figure("Best AUC", f"{own.max():.4f}", "0.5 is guessing, 1.0 is perfect."),
        Figure("App's model now", f"{app_score:.4f}", search.app_model),
        Figure("Versions tried", f"{len(own)}"),
        key="approach",
    )
    st.caption(
        "Scored on real prices from 2006 to 2017. The best of many tries looks better than it is, "
        "and none of the new versions is proven on later years, so the app does not use them."
    )
