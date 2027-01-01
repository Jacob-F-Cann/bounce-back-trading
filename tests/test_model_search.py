from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from stockrec import model_search, quant_inputs
from stockrec.features import get_calendar
from stockrec.model_search import Candidate
from stockrec.synthetic import CONFIG, make_earnings, make_prices

LAST_DAY = "2026-03-31"
LOGISTIC = LogisticRegression()
JUMP, VOLATILITY = (model_search.QUESTIONS[name] for name in ("jump", "volatility"))


def make_vix(prices):
    dates = get_calendar(prices, CONFIG.benchmark)
    return pd.Series(18 + 6 * np.sin(np.arange(len(dates)) / 30), index=dates)


def prepare(question):
    prices = make_prices("jump", seed=0)
    filed, vix = make_earnings(prices, 0), make_vix(prices)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_search, "LAST_DAY", LAST_DAY)
        return model_search.prepare(question, prices, filed, vix, CONFIG)


@pytest.fixture(scope="module")
def data():
    return prepare(JUMP)


@pytest.fixture(scope="module")
def month():
    return prepare(VOLATILITY)


@pytest.fixture
def search(data, tmp_path, monkeypatch):
    monkeypatch.setattr(model_search, "SPLIT", "2025-01-01")
    question = replace(JUMP, results=tmp_path / "results.csv", scores=tmp_path / "scores")
    here = data._replace(question=question)

    def go(candidates, retrain=126):
        return list(model_search.run(candidates, here, retrain, CONFIG))

    go.data, go.results, go.folder = here, question.results, question.scores
    return go


def test_nothing_after_the_last_day_is_used(data):
    assert model_search.LAST_DAY == "2017-12-31"  # docs/MODEL_SEARCH.md
    assert data.calendar.max() <= pd.Timestamp(LAST_DAY)
    # The outcome needs six later trading days, and they must be inside the calendar too.
    assert data.positions.max() == len(data.calendar) - CONFIG.jump_horizon - 2


def test_inputs_are_complete_and_grouped(data):
    names = data.inputs.columns
    asked = ["current", "market", "all", "all+gaps", "all+everything"]
    groups = [set(model_search.input_columns(each, names)) for each in asked]
    assert set(model_search.input_columns("risk", names)) < groups[2]
    assert all(small < large for small, large in zip(groups, groups[1:], strict=False))
    quant = (quant_inputs.RANKED | quant_inputs.RAW).values()
    new = {name for group in quant for name in group}
    assert groups[-1] | new == set(names) and not groups[-1] & new
    assert set(model_search.input_columns("all+vix+own", names)) - groups[2] == {
        *quant_inputs.RAW["vix"],
        *quant_inputs.RANKED["own"],
    }
    assert not data.inputs.isna().any(axis=None)
    market = [name for name in data.inputs.columns if name.startswith("market_")]
    assert data.inputs[market].groupby(level="date").nunique().eq(1).all(axis=None)


def test_level_counts_the_sizes_the_largest_move_passed(data):
    level, jump = data.targets["level"], data.targets["jump"]
    assert level.between(0, len(model_search.MOVE_SIZES)).all()
    assert (jump.eq(1) == level.ge(3)).all()  # 5% is the third size


def test_every_volatility_target_points_the_same_way(month):
    """The month of `high_vol` starts a day later, so the four agree closely but not fully."""
    targets = month.targets
    assert targets["level"].between(0, len(model_search.CALM_TO_WILD)).all()
    assert (targets["level"].ge(4) == targets["rank"].gt(0.8)).all()  # 80% is the fourth share
    assert (targets["high_vol"].eq(1) == targets["rank"].gt(0.8)).mean() > 0.9
    by_date = targets.groupby(level="date")[["size", "rank"]]
    assert by_date.corr("spearman").xs("size", level=1)["rank"].min() == pytest.approx(1)


@pytest.mark.parametrize(("name", "horizon"), [("data", 5), ("month", 21)])
def test_training_rows_end_before_each_block(name, horizon, request):
    data = request.getfixturevalue(name)
    last_days = []

    class Spy(LogisticRegression):
        def fit(self, X, y):
            last_days.append(data.calendar.get_loc(X.index.get_level_values("date").max()))
            return super().fit(X, y)

    spy = Candidate("spy", Spy(), target=data.question.outcome)
    scores = model_search.walk_forward(spy, data, 126, CONFIG)
    assert scores.index.equals(data.inputs.index[data.tested])
    first = data.positions[data.tested].min()
    starts = first + 126 * np.arange(len(last_days))
    assert (starts - np.array(last_days) > horizon + CONFIG.embargo).all()


def test_a_candidate_can_learn_from_every_day(data):
    dates = []

    class Spy(LogisticRegression):
        def fit(self, X, y):
            dates.append(data.calendar.get_indexer(X.index.unique("date")))
            return super().fit(X, y)

    for every in (None, 1):
        spy = Candidate("spy", Spy(), train_every=every)
        scores = model_search.walk_forward(spy, data, 10_000, CONFIG)
        assert scores.index.equals(data.inputs.index[data.tested])
    usual, daily = dates
    assert set(np.diff(usual)) == {CONFIG.train_step} and set(np.diff(daily)) == {1}
    last_known = data.positions[data.tested].min() - CONFIG.jump_horizon - CONFIG.embargo
    assert usual.max() <= daily.max() < last_known


def test_every_try_is_saved_once_and_ranked(search):
    regressor = HistGradientBoostingRegressor(max_iter=20, random_state=0)
    models = [Candidate("a", LOGISTIC), Candidate("b", regressor, "all", "level")]
    rows = search(models)
    assert {row["name"] for row in rows} == {"a", "b"} and search(models) == []
    assert len(search(models[:1], retrain=252)) == 1  # another schedule is another try
    board = model_search.read_results(search.results)
    assert len(board) == 3 and board["auc"].is_monotonic_decreasing
    assert board["auc"].between(0.5, 1).all()  # the made-up data has a real pattern
    assert len(list(search.folder.iterdir())) == 3


def test_a_blend_is_saved_once_like_any_other_try(search, data):
    search([Candidate("a", LOGISTIC), Candidate("b", LOGISTIC, "all")])
    row = model_search.blend("mix", ["a", "b"], search.data, 126, CONFIG)
    assert row["inputs"] == "a+b" and 0.5 < row["auc"] < 1
    assert "mix" in set(model_search.read_results(search.results)["name"])
    with pytest.raises(ValueError, match="has been tried"):
        model_search.blend("mix", ["a", "b"], search.data, 126, CONFIG)


def test_averaging_uses_ranks_not_sizes():
    index = pd.MultiIndex.from_product([["2017-01-03"], list("ABC")], names=["date", "ticker"])
    small, large = pd.Series([0.1, 0.2, 0.3], index), pd.Series([900, 100, 500], index)
    assert model_search.average_ranks([small, large]).round(3).tolist() == [0.667, 0.5, 0.833]


def test_round_one_can_be_loaded_and_names_must_differ(tmp_path):
    candidates = model_search.load_candidates(Path("experiments/search_round_1.py"))
    assert len(candidates) == 107
    path = tmp_path / "twice.py"
    path.write_text(
        "from stockrec.model_search import Candidate\nCANDIDATES = [Candidate('a', None)] * 2"
    )
    with pytest.raises(ValueError, match="share a name"):
        model_search.load_candidates(path)
