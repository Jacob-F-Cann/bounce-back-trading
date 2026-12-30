from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from stockrec.config import Config
from stockrec.evaluate import auc_by_date, evaluate, flag_top, format_report
from stockrec.features import compute_features, get_calendar, make_labels
from stockrec.model import predict_oos
from stockrec.screen import apply_screen
from stockrec.synthetic import BENCHMARK, CONFIG, make_prices

CFG = CONFIG


def prepare(mode, seed):
    prices = make_prices(mode, seed=seed)
    features = compute_features(prices, BENCHMARK)
    labels = make_labels(prices, BENCHMARK, CFG.horizon)
    screen = apply_screen(features, CFG)
    return features, labels, screen, get_calendar(prices, BENCHMARK)


def run(features, labels, screen, calendar):
    oos = predict_oos(features, labels, calendar, CFG)
    return evaluate(oos, labels, features, screen, CFG)


@pytest.fixture(scope="module")
def signal_data():
    return {seed: prepare("signal", seed) for seed in range(3)}


def hand_case(excess_by_date, prob_by_date):
    """Frames for evaluate() from per-date lists of excess returns and scores."""
    dates = pd.bdate_range("2021-01-04", periods=len(excess_by_date)).as_unit("ns")
    tickers = [f"T{i:02d}" for i in range(len(excess_by_date[0]))]
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    excess = np.concatenate(excess_by_date).astype("float64")
    labels = pd.DataFrame(
        {"excess_ret": excess, "beat": (excess > 0).astype("float64"), "label_end": dates[-1]},
        index=index,
    )
    oos = pd.DataFrame({"prob": np.concatenate(prob_by_date), "fold": 0}, index=index)
    features = pd.DataFrame({"mom_12_1": np.tile(np.arange(len(tickers)), len(dates))}, index=index)
    screen = pd.DataFrame({"screen_score": 0.5, "passed": True}, index=index)
    return oos, labels, features, screen


def test_perfect_scorer():
    rng = np.random.default_rng(0)
    excess = [rng.normal(size=12) for _ in range(5)]
    report = evaluate(*hand_case(excess, excess), CFG)
    assert report.n_test_dates == 5
    np.testing.assert_allclose(report.by_date["ic_model"], 1.0)
    assert report.summary.loc["model", "mean_ic"] == pytest.approx(1.0)
    assert report.summary.loc["model", "auc"] > 0.9
    assert report.summary.loc["screen", "mean_ic"] == 0.0  # constant score: undefined IC


def test_turnover_cost_is_exact():
    excess = [np.linspace(-0.05, 0.05, 10)] * 3
    prob = [np.zeros(10) for _ in range(3)]
    for day, top in enumerate([(0, 1), (0, 2), (0, 2)]):
        prob[day][list(top)] = 1.0
    report = evaluate(*hand_case(excess, prob), CFG)
    gross = np.array([excess[0][list(t)].mean() for t in [(0, 1), (0, 2), (0, 2)]])
    cost = 2 * 10 / 1e4 * np.array([1.0, 0.5, 0.0])
    np.testing.assert_allclose(report.by_date["net_model"], gross - cost, rtol=0, atol=1e-15)
    model = report.summary.loc["model"]
    assert model["top_excess"] - model["top_excess_net"] == pytest.approx(cost.mean())


def test_too_few_dates_and_thin_dates():
    rng = np.random.default_rng(0)
    excess = [rng.normal(size=12) for _ in range(5)]
    report = evaluate(*hand_case(excess, excess), CFG)
    assert not report.checks["enough_dates"] and not report.has_edge
    thin = evaluate(*hand_case(excess, excess), replace(CFG, min_names=13))
    assert thin.n_test_dates == 0 and not thin.has_edge


def test_no_predictions(signal_data):
    features, labels, screen, calendar = signal_data[0]
    oos = predict_oos(features, labels, calendar[: CFG.min_train], CFG)
    report = evaluate(oos, labels, features, screen, CFG)
    assert report.n_test_dates == 0 and report.by_date.empty
    assert not report.has_edge and not any(report.checks.values())
    assert all(type(v) is bool for v in report.checks.values())
    assert "VERDICT: NO EDGE" in format_report(report, CFG, "yfinance")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_signal_has_edge(signal_data, seed):
    report = run(*signal_data[seed])
    assert report.has_edge, f"{report.checks}\n{report.summary}"
    text = format_report(report, CFG, "synthetic", n_trials=3)
    assert text.startswith("SYNTHETIC DATA")
    assert "VERDICT: EDGE DETECTED (historical, out of sample)" in text
    assert "Trials run so far: 3" in text


def test_noise_rarely_has_edge():
    edges = [seed for seed in range(10) if run(*prepare("noise", seed)).has_edge]
    assert len(edges) <= 1, edges


def test_shuffled_labels_have_no_edge(signal_data):
    features, labels, screen, calendar = signal_data[0]
    rng = np.random.default_rng(0)
    shuffled = labels.copy()
    columns = ["excess_ret", "beat"]
    for rows in labels.groupby(level="date").indices.values():
        shuffled.iloc[rows, :2] = labels[columns].iloc[rng.permutation(rows)].to_numpy()
    assert list(shuffled.columns[:2]) == columns
    assert not run(features, shuffled, screen, calendar).has_edge


def test_flag_top_and_auc_by_date():
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2024-01-02", "2024-01-03"]), list("ABCDE")], names=["date", "ticker"]
    )
    data = pd.DataFrame(
        {"score": [1, 2, 3, 4, 5] + [7] * 5, "up": [0, 0, 0, 0, 1] + [0] * 5}, index=index
    )
    flagged = flag_top(data["score"], Config())
    assert flagged.tolist() == [False] * 4 + [True] + [False] * 5  # a flat date flags nobody
    out = auc_by_date(data, "up", ["score"])
    assert out.to_dict("list") == {"n_names": [5], "auc_score": [1.0]}  # one-class date skipped


def test_auc_by_date_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2021-01-04", periods=30).as_unit("ns")
    index = pd.MultiIndex.from_product([dates, range(40)], names=["date", "ticker"])
    data = pd.DataFrame({"score": rng.integers(0, 8, 1200), "up": rng.integers(0, 2, 1200)}, index)
    data.loc[dates[3], "up"] = 1  # one class only: no AUC for this date
    out = auc_by_date(data, "up", ["score"])
    assert dates[3] not in out.index and len(out) == 29
    for date, value in out["auc_score"].items():
        day = data.loc[date]
        assert value == pytest.approx(roc_auc_score(day["up"], day["score"]), abs=1e-12)
