import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

pytest.importorskip("torch")

from stockrec.networks import SizeNetwork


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
