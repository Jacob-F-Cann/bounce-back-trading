import sqlite3
from contextlib import closing
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stockrec import database, jump, modelling_tables, screening_tables, views
from stockrec.config import JUMP_FEATURES
from stockrec.explain import explain
from stockrec.features import get_calendar, make_jump_labels
from stockrec.model import rank_features
from stockrec.recommend import analyse, recommend
from stockrec.synthetic import BENCHMARK, CONFIG, make_earnings, make_prices

WATCH = ["SYN_001", "SYN_002"]
ERA = "2025-09-01"
CFG = replace(CONFIG, ai_era_from=ERA)


def query(path, sql):
    with closing(sqlite3.connect(path)) as conn:
        return pd.read_sql_query(sql, conn)


def count(path, table):
    return int(query(path, f"SELECT COUNT(*) AS n FROM {table}")["n"][0])


def cut(frame, n):
    """The prices without the last n dates."""
    dates = frame.index.get_level_values("date")
    return frame[dates <= dates.unique().sort_values()[-1 - n]]


@pytest.fixture(scope="module")
def full():
    return make_prices("jump", n_tickers=15)


@pytest.fixture(scope="module")
def run(full):
    """Prices without the last 10 dates, their filing dates and their analysis."""
    prices = cut(full, 10)
    filed = make_earnings(full)
    return prices, filed, analyse(prices, CFG, "synthetic", filed)


@pytest.fixture(scope="module")
def modelled(run, tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "saved.db"
    prices, filed, analysis = run
    return path, modelling_tables.save_run(path, analysis, prices, filed, CFG)


def save_screen(path, prices, analysis, watch=WATCH):
    table = recommend(analysis, prices, watch, CFG)
    return screening_tables.save_screen(path, analysis, table, prices, watch, ["SYN_003"], 0.2, CFG)


# database.py


def test_values_are_stored_as_plain_sqlite_types(tmp_path):
    rows = pd.DataFrame(
        {
            "day": pd.to_datetime(["2024-01-02", None]),
            "yes": pd.array([True, None], dtype="boolean"),
            "n": pd.array([3, None], dtype="Int64"),
            "x": np.array([0.5, np.nan]),
            "i": np.array([1, 2]),
        }
    )
    path = tmp_path / "a.db"
    with database.connect(path, "CREATE TABLE IF NOT EXISTS t (day, yes, n, x, i);", 1) as conn:
        database.insert(conn, "t", rows)
        kinds = "typeof(day), typeof(yes), typeof(n), typeof(x), typeof(i)"
        found = conn.execute(f"SELECT day, yes, n, {kinds} FROM t").fetchall()
    assert found[0] == ("2024-01-02", 1, 3, "text", "integer", "integer", "real", "integer")
    assert found[1] == (None, None, None, "null", "null", "null", "null", "integer")


def test_a_failed_save_leaves_nothing(tmp_path):
    path, schema = tmp_path / "a.db", "CREATE TABLE IF NOT EXISTS t (x);"
    with pytest.raises(RuntimeError), database.connect(path, schema, 1) as conn:
        database.insert_one(conn, "t", {"x": 1})
        raise RuntimeError
    assert count(path, "t") == 0


def test_another_table_layout_is_refused_and_untouched(tmp_path):
    path, schema = tmp_path / "a.db", "CREATE TABLE IF NOT EXISTS t (x);"
    with database.connect(path, schema, 1) as conn:
        database.insert_one(conn, "t", {"x": 1})
    with pytest.raises(ValueError, match="layout 1"), database.connect(path, schema, 2):
        pass
    assert count(path, "t") == 1


# screening_tables.py


def test_screen_is_saved_once_per_watchlist(tmp_path, run):
    path = tmp_path / "saved.db"
    prices, _, analysis = run
    first = save_screen(path, prices, analysis)
    assert save_screen(path, prices, analysis) == first
    assert save_screen(path, prices, analysis, ["SYN_004"]) != first
    assert count(path, "screen_runs") == 2
    assert count(path, "screened_stocks") == 2 * len(analysis.features)


def test_saved_screen_matches_the_ranking(tmp_path, run):
    path = tmp_path / "saved.db"
    prices, _, analysis = run
    save_screen(path, prices, analysis)
    table = recommend(analysis, prices, WATCH, CFG)
    saved = query(path, "SELECT * FROM latest_ranking").set_index("ticker")
    ranked = table[table["passed"]]
    assert list(saved.index[: len(ranked)]) == list(ranked.index)
    same = table.loc[saved.index]
    np.testing.assert_allclose(saved["final_score"], same["final_score"])
    assert saved["jump_flag"].astype(bool).tolist() == same["jump_flag"].tolist()
    np.testing.assert_allclose(saved["vol_63"], analysis.features.loc[saved.index, "vol_63"])
    last = prices["close"].unstack("ticker").iloc[-1]
    np.testing.assert_allclose(saved["close"], last[saved.index])
    assert saved.index[saved["ai_group"] == 1].tolist() == ["SYN_003"]


def test_performance_starts_at_the_close_after_the_ranking(tmp_path, run, full):
    path = tmp_path / "saved.db"
    prices, filed, analysis = run
    save_screen(path, prices, analysis)
    assert count(path, "performance_since") == 0  # no later prices yet
    save_screen(path, full, analyse(full, CFG, "synthetic", filed))
    since = query(path, "SELECT * FROM performance_since WHERE run_id = 1").set_index("ticker")
    close = full["close"].unstack("ticker").iloc[-10:]  # the dates after the first ranking
    grown = close.iloc[-1] / close.iloc[0] - 1
    assert set(since["bought"]) == {f"{close.index[0]:%Y-%m-%d}"}
    np.testing.assert_allclose(since["stock_return"], grown[since.index])
    expected = grown[since.index] - grown[BENCHMARK]
    np.testing.assert_allclose(since["excess_return"], expected, atol=1e-12)


def test_choices_are_saved_with_their_run(tmp_path, run):
    path = tmp_path / "saved.db"
    prices, _, analysis = run
    run_id = save_screen(path, prices, analysis)
    names = ["SYN_002", "SYN_001"]
    close = views.close_table(prices, BENCHMARK)[[*names, BENCHMARK]].tail(100)
    falls = views.drawdown(close)
    corr = views.cluster_corr(views.close_table(prices, BENCHMARK), names, BENCHMARK)
    screening_tables.save_filter(path, run_id, {"calm": True}, names)
    screening_tables.save_comparison(path, run_id, close, falls, corr)
    screening_tables.save_selection(path, run_id, names, "stock page")

    assert count(path, "filter_matches") == count(path, "selections") == 2
    stocks = query(path, "SELECT * FROM compared_stocks").set_index("ticker")
    assert set(stocks.index) == {*names, BENCHMARK}
    np.testing.assert_allclose(stocks["worst_fall"], falls.min()[stocks.index])
    pair = query(path, "SELECT * FROM compared_pairs").iloc[0]
    assert (pair["ticker_a"], pair["ticker_b"]) == ("SYN_001", "SYN_002")
    assert pair["correlation"] == pytest.approx(corr.loc["SYN_001", "SYN_002"])


def test_a_choice_needs_a_saved_run(tmp_path):
    with pytest.raises(sqlite3.IntegrityError):
        screening_tables.save_selection(tmp_path / "saved.db", 99, ["SYN_001"], "stock page")


# modelling_tables.py


def test_every_test_result_is_saved(modelled, run):
    path, _ = modelled
    analysis = run[2]
    tests = query(path, "SELECT * FROM model_tests").set_index(["model", "era"])
    assert len(tests) == 6
    assert tests.loc[("jump", "history"), "n_dates"] == analysis.jump.n_test_dates
    assert bool(tests.loc[("risk", "history"), "met_every_check"]) == analysis.risk.reliable
    assert not tests.xs("ai", level="era")["used_in_app"].any()
    auc = query(
        path,
        "SELECT value FROM test_metrics "
        "WHERE model = 'jump' AND era = 'history' AND scorer = 'model' AND metric = 'auc'",
    )
    assert auc["value"][0] == pytest.approx(analysis.jump.summary.loc["model", "auc"])


def test_predictions_and_outcomes_match_the_inputs_table(modelled, run):
    path, _ = modelled
    scored = run[2].risk.scored
    saved = query(path, "SELECT * FROM predictions WHERE model = 'risk' AND era = 'history'")
    assert len(saved) == len(scored)
    assert saved["probability"].sum() == pytest.approx(scored["model"].sum())
    joined = query(
        path,
        "SELECT p.happened, CASE p.model WHEN 'jump' THEN i.jump WHEN 'risk' THEN i.high_vol "
        "ELSE i.beat END AS outcome FROM predictions p LEFT JOIN model_inputs i "
        "USING (date, ticker)",
    )
    assert (joined["happened"] == joined["outcome"]).all()


def test_no_training_date_is_in_the_ai_era(modelled):
    path, _ = modelled
    last = query(path, "SELECT model, MAX(date) AS last FROM training_dates GROUP BY model")
    assert len(last) == 3
    assert (last["last"] < ERA).all()


def test_shap_values_add_up_to_todays_scores(modelled, run):
    path, _ = modelled
    prices, filed, _ = run
    features = jump.jump_features(prices, filed, CFG)
    labels = make_jump_labels(prices, BENCHMARK, CFG.jump_horizon, CFG.jump_size)
    calendar = get_calendar(prices, BENCHMARK)
    fitted = jump.fit_today(features, labels, calendar, CFG)
    ranks = rank_features(features.loc[[calendar[-1]]], JUMP_FEATURES).droplevel("date")
    today = pd.Series(fitted.predict_proba(ranks)[:, 1], ranks.index)
    saved = query(path, "SELECT * FROM today_scores WHERE model = 'jump'").set_index("ticker")
    assert len(saved) == len(today)
    np.testing.assert_allclose(saved["probability"], today[saved.index], atol=1e-6)
    effects = query(path, "SELECT SUM(effect) AS e FROM shap_values WHERE model = 'jump'")
    assert effects["e"][0] == pytest.approx(
        explain(run[2].explainable["jump"]).today.values.to_numpy().sum()
    )


def test_an_identical_run_is_saved_once(modelled, run):
    path, mark = modelled
    prices, filed, analysis = run
    assert modelling_tables.save_run(path, analysis, prices, filed, CFG) == mark
    assert count(path, "model_runs") == 1


def test_one_file_links_a_ranking_to_its_models(tmp_path, run):
    path = tmp_path / "saved.db"
    prices, filed, analysis = run
    model_run_id = modelling_tables.save_run(path, analysis, prices, filed, CFG)
    table = recommend(analysis, prices, WATCH, CFG)
    rest = (path, analysis, table, prices, WATCH, [], 0.2, CFG)
    with pytest.raises(sqlite3.IntegrityError):  # there is no such model run
        screening_tables.save_screen(*rest, model_run_id=model_run_id + 1)
    screening_tables.save_screen(*rest, model_run_id=model_run_id)
    joined = query(
        path,
        "SELECT ticker, t.probability FROM latest_ranking "
        "JOIN screen_runs USING (run_id) JOIN today_scores t USING (model_run_id, ticker) "
        "WHERE t.model = 'jump'",
    )
    assert sorted(joined["ticker"]) == sorted(analysis.features.index)
    assert joined["probability"].between(0, 1).all()


def test_a_new_run_keeps_old_results_but_only_its_own_details(tmp_path, run):
    path = tmp_path / "saved.db"
    prices, filed, analysis = run
    first = modelling_tables.save_run(path, analysis, prices, filed, CFG)
    rows = count(path, "model_inputs")
    without = analyse(prices, CFG, "synthetic")  # no filing dates, so no jump model
    modelling_tables.save_run(path, without, prices, None, CFG)
    assert query(path, "SELECT has_details FROM model_runs")["has_details"].tolist() == [0, 1]
    assert count(path, "model_tests") == 6 + 4
    assert "jump" not in set(query(path, "SELECT DISTINCT model FROM predictions")["model"])
    # Returning to the first data brings its details back without a third run.
    assert modelling_tables.save_run(path, analysis, prices, filed, CFG) == first
    assert query(path, "SELECT has_details FROM model_runs")["has_details"].tolist() == [1, 0]
    assert count(path, "model_inputs") == rows
