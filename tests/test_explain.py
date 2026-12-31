import numpy as np
import pandas as pd
import pytest

from stockrec import explain, jump, model
from stockrec.config import FEATURES, JUMP_FEATURES
from stockrec.features import compute_features, get_calendar, make_jump_labels, make_labels
from stockrec.synthetic import BENCHMARK, CONFIG, make_earnings, make_prices


def chance(log_odds):
    return 1 / (1 + np.exp(-log_odds))


@pytest.fixture(scope="module")
def linear():
    prices = make_prices("signal")
    calendar = get_calendar(prices, BENCHMARK)
    features = compute_features(prices, BENCHMARK)
    labels = make_labels(prices, BENCHMARK, CONFIG.horizon)
    fitted = model.fit_final(features, labels, calendar, CONFIG)
    rows = model.training_rows(features, calendar, CONFIG)
    return fitted, explain.explain(explain.explainable(fitted, rows.tail(40), rows))


@pytest.fixture(scope="module")
def trees():
    prices = make_prices("jump")
    calendar = get_calendar(prices, BENCHMARK)
    features = jump.jump_features(prices, make_earnings(prices), CONFIG)
    labels = make_jump_labels(prices, BENCHMARK, CONFIG.jump_horizon, CONFIG.jump_size)
    fitted = jump.fit_today(features, labels, calendar, CONFIG)
    rows = model.training_rows(features, calendar, CONFIG, JUMP_FEATURES, CONFIG.jump_horizon)
    return fitted, explain.explain(explain.explainable(fitted, rows.tail(40), rows))


@pytest.mark.parametrize("kind, columns", [("linear", FEATURES), ("trees", JUMP_FEATURES)])
def test_values_add_up_to_the_probability(kind, columns, request):
    fitted, explanation = request.getfixturevalue(kind)
    for part in (explanation.today, explanation.past):
        score = explanation.baseline + part.values.sum(axis=1)
        np.testing.assert_allclose(chance(score), fitted.predict_proba(part.inputs)[:, 1])
        assert list(part.values.columns) == columns and part.values.index.equals(part.inputs.index)
    assert len(explanation.past.values) == explain.SAMPLE


def test_only_trees_have_interactions(linear, trees):
    assert (linear[1].interactions == 0).all().all() and explain.related_inputs(linear[1]) == []
    joint = trees[1].interactions
    np.testing.assert_allclose(joint, joint.T, atol=1e-9)
    assert explain.related_inputs(trees[1])


def test_related_inputs_are_ordered_and_need_a_real_effect(linear):
    names = ["a", "b", "c"]
    values = pd.DataFrame([[3.0, 2.0, 1.0], [-3.0, -2.0, -1.0]], columns=names)
    joint = pd.DataFrame([[0, 0.5, 0.2], [0.5, 0, 0.9], [0.2, 0.9, 0]], names, names)
    explained = explain.Explained(values, values)
    made_up = explain.Explanation(0.0, explained, explained, joint)
    assert explain.related_inputs(made_up) == [("b", "c"), ("a", "b")]  # a-c is under a tenth
    assert explain.related_inputs(made_up, most=1) == [("b", "c")]


def test_linear_values_refuses_trees(trees):
    with pytest.raises(ValueError):
        explain.linear_values(model.build_model("hgb"), trees[1].today.inputs)


def test_no_stock_to_score_today(trees):
    fitted, explanation = trees
    none = explanation.today.inputs.iloc[:0]
    empty = explain.explain(explain.explainable(fitted, none, explanation.past.inputs))
    assert empty.today.values.empty and list(empty.today.values.columns) == JUMP_FEATURES
