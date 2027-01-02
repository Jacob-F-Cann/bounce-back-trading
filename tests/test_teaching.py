import pandas as pd
import pytest

from stockrec import search_summary, teaching
from stockrec.model_search import QUESTIONS, read_results
from ui import diagrams

RESULTS = {name: read_results(question.results) for name, question in QUESTIONS.items()}


@pytest.fixture(scope="module")
def lesson():
    return teaching.make_lesson()


def miss(learned, lesson):
    return (learned - lesson.truth).abs().mean().mean()


def test_what_the_page_says_about_each_approach_is_true(lesson):
    misses = {name: miss(lesson.final(name), lesson) for name in lesson.stages}
    assert max(misses, key=misses.get) == teaching.LINEAR
    assert min(misses, key=misses.get) == teaching.BLEND
    # Boosted trees start to learn noise: 60 trees beat 150.
    boosted = lesson.stages[teaching.BOOSTED]
    assert miss(boosted[60], lesson) < miss(boosted[150], lesson) < miss(boosted[1], lesson)
    # The forest's average beats its single trees.
    assert misses[teaching.FOREST] < min(miss(tree, lesson) for tree in lesson.single_trees)


def test_only_the_linear_model_misses_the_jump_before_a_report(lesson):
    def jump(learned):
        row = learned.loc[80]
        return row[teaching.REPORT_WINDOW] - row[teaching.REPORT_WINDOW + 3]

    assert jump(lesson.truth) > 0.4 and jump(lesson.final(teaching.LINEAR)) < 0.1
    for name in (teaching.BOOSTED, teaching.FOREST, teaching.NETWORK, teaching.BLEND):
        assert jump(lesson.final(name)) > 0.2


def test_the_tree_diagram_has_every_node_and_asks_about_the_report_first(lesson):
    text = diagrams.tree(lesson.small_tree)
    assert text.splitlines()[1].strip() == 'n0["Report within 5 days?"]'
    assert text.count("|yes|") == text.count("|no|") == 3
    assert text.count("% chance") == 4


@pytest.mark.parametrize(("question", "app_score"), [("jump", 0.8316), ("volatility", 0.8873)])
def test_summaries_match_the_search_results(question, app_score):
    results = RESULTS[question]
    tries = search_summary.tries(results, question)
    assert len(tries) == len(results)
    best = tries.groupby(level="approach")["auc"].max()
    assert best.idxmax() == teaching.BLEND and set(best.index) == {
        teaching.LINEAR,
        teaching.BOOSTED,
        teaching.FOREST,
        teaching.NETWORK,
        teaching.BLEND,
    }
    assert search_summary.app_score(results, question) == pytest.approx(app_score, abs=1e-4)


def test_each_kind_of_model_is_named_right():
    def approaches(question, name):
        tries = search_summary.tries(RESULTS[question], question)
        return set(tries.xs(name, level="name").index)

    assert approaches("jump", "app-current") == {teaching.BOOSTED}
    assert approaches("jump", "r12-daily-trees") == {teaching.BOOSTED}
    assert approaches("jump", "r12-daily-forest") == {teaching.FOREST}
    assert approaches("jump", "r12-daily-network") == {teaching.NETWORK}
    assert approaches("jump", "r12-order-00") == {teaching.NETWORK}
    assert approaches("volatility", "app-0") == {teaching.LINEAR}
    assert approaches("volatility", "v4-app-expected") == {teaching.LINEAR}


def test_report_inputs_added_most_in_both_searches():
    gains = search_summary.group_gains(RESULTS["jump"])
    assert gains.index[0] == "timing" and isinstance(gains, pd.Series) and len(gains) == 9
    gains = search_summary.volatility_gains(RESULTS["volatility"])
    assert list(gains.index) == ["ten", "expected", "nine", "timing"]
    assert gains["expected"] == pytest.approx(0.0084, abs=1e-4)
