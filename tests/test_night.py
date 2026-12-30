import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from stockrec import night, night_runs
from stockrec.synthetic import CONFIG as CFG
from stockrec.synthetic import make_earnings, make_prices


def same_as_current(X_train, y_train, X_test):
    """The settings of the 5% day model in jump.py."""
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0
    )
    return model.fit(X_train, y_train).predict_proba(X_test)[:, 1]


def constant(X_train, y_train, X_test):
    return np.zeros(len(X_test))


@pytest.fixture(scope="module")
def raw():
    prices = make_prices("jump", seed=0)
    return prices, make_earnings(prices, 0)


@pytest.fixture(scope="module")
def history(raw):
    last = raw[0].index.get_level_values("date").max()
    return night.make_history(*raw, last, CFG)


def test_history_ends_on_its_last_day_and_ignores_later_data(raw, history):
    prices, earnings = raw
    last = history.calendar[600]
    spoiled = prices.copy()
    spoiled.loc[spoiled.index.get_level_values("date") > last] = 1e6
    cut = night.make_history(spoiled, earnings, last, CFG)
    assert cut.calendar[-1] == last
    assert cut.prices.index.get_level_values("date").max() == last
    assert cut.earnings["date"].max() <= last
    days = history.features.index.get_level_values("date")
    pd.testing.assert_frame_equal(cut.features, history.features[days <= last])


def test_a_copy_of_the_current_model_gains_nothing(history):
    table, dates = night.compare(night.Version(same_as_current), night.JUMP, history, None, CFG)
    current = table.set_index("rival").loc["current"]
    assert len(dates) > 20
    assert current["gain"] == 0 and current["auc_new"] == current["auc_rival"]
    assert table["rival"].tolist() == ["current", *night.JUMP.rules]


def test_since_limits_the_dates_and_averaged_models_face_averaged_rivals(history):
    since = f"{history.calendar[700]:%Y-%m-%d}"
    version = night.Version(same_as_current, n_fits=2)
    table, dates = night.compare(version, night.JUMP, history, since, CFG)
    assert dates.min() >= pd.Timestamp(since)
    assert table["rival"].tolist()[:2] == ["current", "current_averaged"]


def test_volatility_question_runs(history):
    table, _ = night.compare(night.Version(constant), night.RISK, history, None, CFG)
    assert (table["auc_new"] == 0.5).all() and (table["gain"] < 0).all()


def past_move(history):
    return history.features[["ret_5"]].rename(columns={"ret_5": "extra"})


def next_move(history):
    later = history.features["ret_5"].groupby(level="ticker").shift(-5)
    return later.to_frame("extra")


def test_new_inputs_reach_the_model_and_may_not_look_ahead(history):
    seen = []

    def spy(X_train, y_train, X_test):
        seen.append((X_train.index.is_monotonic_increasing, list(X_test.columns)))
        return constant(X_train, y_train, X_test)

    version = night.Version(spy, ranked=["vol_63", "extra"], raw=("vol_21",), new_inputs=past_move)
    night.compare(version, night.JUMP, history, None, CFG)
    assert set(map(str, seen)) == {str((True, ["vol_63", "extra", "vol_21"]))}
    leaky = night.Version(spy, ranked=["extra"], new_inputs=next_move)
    with pytest.raises(ValueError, match="use later data: extra"):
        night.compare(leaky, night.JUMP, history, None, CFG)


def test_an_input_that_looks_ahead_only_late_in_the_history_is_caught(history):
    def leaks_late(some):
        extra = past_move(some)
        late = extra.index.get_level_values("date") >= history.calendar[-200]
        extra.loc[late, "extra"] = next_move(some).loc[late, "extra"]
        return extra

    version = night.Version(constant, ranked=["extra"], new_inputs=leaks_late)
    with pytest.raises(ValueError, match="use later data: extra"):
        night.check_no_lookahead(version, history, CFG)


def test_training_rows_end_before_the_test_dates(history):
    gaps = []

    def spy(X_train, y_train, X_test):
        ends = [X.index.get_level_values("date") for X in (X_train, X_test)]
        gaps.append(
            history.calendar.get_loc(ends[1].min()) - history.calendar.get_loc(ends[0].max())
        )
        return constant(X_train, y_train, X_test)

    night.compare(night.Version(spy), night.JUMP, history, None, CFG)
    assert min(gaps) >= CFG.jump_horizon + CFG.embargo + 2


def test_missing_scores_are_refused(history):
    version = night.Version(lambda X, y, X_test: np.full(len(X_test), np.nan))
    with pytest.raises(ValueError, match="missing scores"):
        night.compare(version, night.JUMP, history, None, CFG)


@pytest.mark.parametrize(
    "gain, tstat, n_dates, design_gain, failed",
    [
        (0.005, 3.0, 200, 0.001, set()),
        (0.0049, 9.0, 200, 0.001, {"beats_current"}),
        (0.02, 2.99, 200, 0.001, {"beats_current", "beats_vol_63"}),
        (0.02, 9.0, 199, 0.001, {"enough_dates"}),
        (0.02, 9.0, 200, 0.0, {"gains_on_design"}),
        (np.nan, np.nan, 200, 0.001, {"beats_current", "beats_vol_63"}),
    ],
)
def test_candidate_marks(gain, tstat, n_dates, design_gain, failed):
    rows = [[rival, 0.8, 0.7, gain, tstat] for rival in ("current", "vol_63")]
    table = pd.DataFrame(rows, columns=night.RESULT_COLUMNS)
    checks = night.candidate_checks(table, n_dates, design_gain, night.JUMP)
    assert {name for name, passed in checks.items() if not passed} == failed


def test_a_higher_t_can_be_asked_for():
    table = pd.DataFrame([["current", 0.8, 0.7, 0.1, 3.2]], columns=night.RESULT_COLUMNS)
    assert all(night.candidate_checks(table, 300, 0.01, night.JUMP).values())
    assert not all(night.candidate_checks(table, 300, 0.01, night.JUMP, 3.5).values())


def test_periods_and_marks_match_the_rules():  # docs/NIGHT_RULES.md
    assert night.PERIODS == {
        "design": (None, "2012-12-31"),
        "validation": ("2013-01-01", "2017-12-31"),
    }
    assert (night.MIN_GAIN, night.MIN_TSTAT) == (0.005, 3.0)
    assert (night.JUMP.min_dates, night.RISK.min_dates) == (200, 50)
    assert (night_runs.FIRST_ADDED, night_runs.MIN_TSTAT_ADDED) == (9, 3.5)
