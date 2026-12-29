import numpy as np
import pandas as pd
import pytest

from stockrec import model
from stockrec.config import FEATURES, RISK_FEATURES, Config
from stockrec.features import compute_features, get_calendar, make_labels
from stockrec.synthetic import BENCHMARK, make_prices

CFG = Config(benchmark=BENCHMARK)


@pytest.fixture(scope="module")
def data():
    prices = make_prices("signal", seed=0)
    calendar = get_calendar(prices, BENCHMARK)
    features = compute_features(prices, BENCHMARK)
    labels = make_labels(prices, BENCHMARK, CFG.horizon)
    return features, labels, calendar


def test_splits_embargo_and_spacing(data):
    _, labels, calendar = data
    CFG = Config(benchmark=BENCHMARK, min_train=756, test_size=252)  # few, long folds
    folds = model.walk_forward_splits(calendar, CFG)
    assert len(folds) == 3
    ends = labels["label_end"].groupby(level="date").first()
    for train, test in folds:
        first = calendar.get_loc(test[0])
        end_positions = calendar.get_indexer(ends[train])
        assert (end_positions >= 0).all()
        assert (first - end_positions > CFG.embargo).all()
        assert train.intersection(test).empty
    tests = np.concatenate([calendar.get_indexer(f.test_dates) for f in folds])
    assert tests[0] == CFG.min_train
    assert (np.diff(tests) == CFG.horizon).all()
    assert tests[-1] + 1 + CFG.horizon <= len(calendar) - 1


def test_splits_bad_test_size_and_short_history(data):
    calendar = data[2]
    with pytest.raises(ValueError):
        model.walk_forward_splits(calendar, Config(test_size=250))
    assert model.walk_forward_splits(calendar[: CFG.min_train], CFG) == []
    # one test position exists but its label is not yet observed
    assert model.walk_forward_splits(calendar[: CFG.min_train + CFG.horizon + 1], CFG) == []


TARGETS = [(FEATURES, "beat"), (RISK_FEATURES, "high_vol")]


@pytest.mark.parametrize("columns, target", TARGETS)
@pytest.mark.parametrize("number", [0, 1, 2])
def test_future_data_does_not_change_the_fit(data, monkeypatch, number, columns, target):
    features, labels, calendar = data
    start = model.walk_forward_splits(calendar, CFG)[number].test_dates[0]
    built = []
    original = model.build_model

    def recording(name="logit"):
        built.append(original(name))
        return built[-1]

    monkeypatch.setattr(model, "build_model", recording)
    kwargs = {"columns": columns, "target": target}
    model.predict_oos(features, labels, calendar, CFG, **kwargs)
    clean = built[number][-1].coef_.copy()

    rng = np.random.default_rng(1)
    bad_features, bad_labels = features.copy(), labels.copy()
    later = features.index.get_level_values("date") >= start
    bad_features.loc[later] = rng.normal(size=(later.sum(), features.shape[1]))
    bad_labels.loc[later, target] = rng.integers(0, 2, later.sum()).astype("float64")
    bad_labels.loc[later, "excess_ret"] = rng.normal(size=later.sum())
    built.clear()
    model.predict_oos(bad_features, bad_labels, calendar, CFG, **kwargs)
    np.testing.assert_array_equal(built[number][-1].coef_, clean)

    # Rebuilding everything from prices that stop before the fold gives the same fit.
    prices = make_prices("signal", seed=0)
    prices = prices[prices.index.get_level_values("date") < start]
    X = model.rank_features(compute_features(prices, BENCHMARK), columns)
    y = make_labels(prices, BENCHMARK, CFG.horizon)[target].reindex(X.index)
    fold = model.walk_forward_splits(calendar, CFG)[number]
    cut = model._fit(X, y, fold.train_dates, "logit")
    np.testing.assert_array_equal(cut[-1].coef_, clean)


def test_one_class_folds_are_skipped(data):
    features, labels, calendar = data
    flat = labels.assign(beat=1.0)
    assert model.predict_oos(features, flat, calendar, CFG).empty


def test_rank_features(data):
    features = data[0]
    ranked = model.rank_features(features)
    assert list(ranked.columns) == FEATURES
    assert ranked.notna().all().all()
    assert (ranked > -0.5).all().all() and (ranked <= 0.5).all().all()
    date = ranked.index.get_level_values("date")[-1]
    alone = model.rank_features(features[features.index.get_level_values("date") == date])
    pd.testing.assert_frame_equal(alone, ranked.loc[[date]])


def test_build_model_names():
    assert len(model.build_model("hgb").steps) == 1
    with pytest.raises(ValueError):
        model.build_model("forest")


def test_predict_oos_schema_and_empty(data):
    features, labels, calendar = data
    oos = model.predict_oos(features, labels, calendar, CFG)
    assert list(oos.dtypes.astype(str)) == ["float64", "int64"]
    assert oos.index.is_monotonic_increasing and oos.index.is_unique
    assert oos["prob"].between(0, 1).all()
    empty = model.predict_oos(features, labels, calendar[: CFG.min_train], CFG)
    assert empty.empty and list(empty.columns) == ["prob", "fold"]
    assert list(empty.dtypes.astype(str)) == ["float64", "int64"]
    assert empty.index.names == ["date", "ticker"]


def test_fit_final_and_explain(data):
    features, labels, calendar = data
    fitted = model.fit_final(features, labels, calendar, CFG)
    X = model.rank_features(features).tail(40)
    parts = model.explain(fitted, X)
    assert parts.index.equals(X.index) and list(parts.columns) == FEATURES
    logits = parts.sum(axis=1) + fitted[-1].intercept_[0]
    np.testing.assert_allclose(1 / (1 + np.exp(-logits)), fitted.predict_proba(X)[:, 1])
    with pytest.raises(ValueError):
        model.explain(model.build_model("hgb"), X)
