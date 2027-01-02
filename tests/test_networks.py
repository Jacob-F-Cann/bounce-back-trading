import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

pytest.importorskip("torch")

import torch

from stockrec.networks import OrderNetwork, SizeNetwork


@pytest.fixture(scope="module")
def rows():
    draw = np.random.default_rng(0)
    X = pd.DataFrame(draw.normal(size=(4000, 4)), columns=list("abcd"))
    level = np.clip(np.round(2 + X["a"] * X["b"] + draw.normal(0, 0.5, 4000)), 0, 5)
    return X, level


@pytest.mark.parametrize("other_sizes", [0.0, 1.0])
def test_it_learns_a_combination_of_inputs(rows, other_sizes):
    X, level = rows
    model = SizeNetwork(other_sizes=other_sizes, passes=20, batch=128, learning_rate=0.01)
    chance = model.fit(X[:3000], level[:3000]).predict(X[3000:])
    assert ((chance > 0) & (chance < 1)).all()
    assert roc_auc_score(level[3000:] >= 3, chance) > 0.85


def test_the_same_settings_give_the_same_result(rows):
    X, level = rows
    model = SizeNetwork(passes=1, n_seeds=1)
    first = model.fit(X, level).predict(X)
    assert np.array_equal(first, clone(model).fit(X, level).predict(X))
    assert not np.allclose(first, SizeNetwork(passes=1, n_seeds=2).fit(X, level).predict(X))


def test_inputs_beyond_the_training_range_count_as_its_edge(rows):
    X, level = rows
    model = SizeNetwork(passes=1, n_seeds=1).fit(X, level)
    edge = pd.DataFrame([X.max()])
    assert model.predict(edge * 100) == pytest.approx(model.predict(edge))


@pytest.fixture(scope="module")
def dated():
    """Twenty stocks a date. How wild the date is hides what sets its stocks apart, input `a`."""
    draw = np.random.default_rng(1)
    index = pd.MultiIndex.from_product([range(200), range(20)], names=["date", "ticker"])
    X = pd.DataFrame(draw.normal(size=(4000, 3)), index, columns=list("abc"))
    wild = np.repeat(draw.normal(0, 3, 200), 20)
    return X, np.clip(np.round(2.5 + X["a"] + wild + draw.normal(0, 0.3, 4000)), 0, 5)


def test_the_order_network_ranks_the_stocks_of_each_date(dated):
    X, level = dated
    model = OrderNetwork(passes=5, batch=100, learning_rate=0.01, n_seeds=1)
    score = pd.Series(model.fit(X[:3000], level[:3000]).predict(X[3000:]), X.index[3000:])
    passed = level[3000:] >= 3
    mixed = passed.groupby(level="date").nunique() == 2
    daily = [roc_auc_score(passed.loc[date], score.loc[date]) for date in mixed.index[mixed]]
    assert np.mean(daily) > 0.9


def test_the_order_network_takes_whole_dates_in_any_row_order(dated):
    X, level = dated
    model = OrderNetwork(passes=1, batch=100, n_seeds=1)
    mixed = X.sample(frac=1, random_state=0)
    model.fit(mixed, level.loc[mixed.index])
    steps = model._batches(mixed)
    assert len(steps) == model._steps_per_pass(len(X)) == 40
    assert sorted(np.concatenate(steps)) == list(range(len(X)))
    dates = [set(mixed.index[rows.numpy()].get_level_values("date")) for rows in steps]
    assert all(len(each) == 5 for each in dates) and len(set().union(*dates)) == 200


def test_a_date_without_a_pair_teaches_nothing(dated):
    X, _ = dated
    everyone = pd.Series(5.0, X.index)
    model = OrderNetwork(passes=1, batch=100, n_seeds=1, weight_decay=0).fit(X, everyone)
    rows = model._batches(X)[0]
    loss = model._loss(torch.randn(len(rows), 5), torch.ones(len(rows), 5), rows, torch.ones(5))
    assert loss == 0
