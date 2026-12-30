import numpy as np
import pandas as pd
import pytest

from stockrec import risk
from stockrec.config import RISK_FEATURES, Config
from stockrec.features import compute_features, get_calendar, make_labels
from stockrec.model import fit_final, rank_features
from stockrec.synthetic import BENCHMARK, CONFIG, make_prices

CFG = CONFIG


def prepare(mode, seed):
    prices = make_prices(mode, seed=seed)
    features = compute_features(prices, BENCHMARK)
    labels = make_labels(prices, BENCHMARK, CFG.horizon)
    return features, labels, get_calendar(prices, BENCHMARK)


def run(features, labels, calendar):
    oos = risk.predict_risk(features, labels, calendar, CFG)
    return risk.evaluate_risk(oos, labels, features, CFG)


@pytest.fixture(scope="module")
def planted():
    return prepare("risk", 0)


@pytest.fixture(scope="module")
def report(planted):
    return run(*planted)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_planted_risk_passes_the_gate(seed):
    result = run(*prepare("risk", seed))
    assert result.reliable, result.checks
    assert result.scorer == "model"


def test_noise_rarely_passes_the_gate():
    assert sum(run(*prepare("noise", seed)).reliable for seed in range(10)) <= 1


def test_report_schema(report):
    assert list(report.summary.index) == ["model", "vol_63", "vol_252"]
    assert list(report.summary.columns) == risk.METRICS
    assert np.isnan(report.summary.loc["model", "gain_tstat"])
    assert list(report.by_date.columns) == ["n_names", "auc_model", "auc_vol_63", "auc_vol_252"]
    assert len(report.by_date) == report.n_test_dates
    assert all(type(v) is bool for v in report.checks.values())
    assert 0.15 < report.chance < 0.25


def hand_case(n_dates=30, n_names=20, seed=0):
    """oos, labels and features where the model's score is exactly right."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_dates).as_unit("ns")
    tickers = [f"T{i:02d}" for i in range(n_names)]
    index = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    high = np.tile(np.arange(n_names) >= n_names - n_names // 5, n_dates).astype("float64")
    labels = pd.DataFrame({"high_vol": high, "dropped": high}, index=index)
    features = pd.DataFrame(
        {"vol_63": rng.random(len(index)), "vol_252": rng.random(len(index))}, index=index
    )
    oos = pd.DataFrame({"prob": high * 0.5 + rng.random(len(index)) * 0.1, "fold": 0}, index=index)
    return oos, labels, features


def test_perfect_scorer():
    result = risk.evaluate_risk(*hand_case(), CFG)
    model = result.summary.loc["model"]
    assert result.reliable and result.n_test_dates == 30
    assert model["auc"] == 1 and model["hit_rate"] == 1
    assert model["drop_flagged"] == 1 and model["drop_rest"] == 0  # drop_rest = 0 passes
    assert result.chance == pytest.approx(0.2)


def test_constant_scorer_flags_nobody_and_fails():
    oos, labels, features = hand_case()
    result = risk.evaluate_risk(oos.assign(prob=0.3), labels, features, CFG)
    model = result.summary.loc["model"]
    assert model["auc"] == 0.5
    assert np.isnan(model["hit_rate"]) and np.isnan(model["drop_flagged"])
    assert not result.reliable and not result.checks["drops_more"]
    assert "NOT PROVEN" in risk.format_risk(result, CFG, "synthetic")


def test_no_drops_at_all_fails():
    oos, labels, features = hand_case()
    result = risk.evaluate_risk(oos, labels.assign(dropped=0.0), features, CFG)
    assert not result.checks["drops_more"]


def test_too_few_dates():
    result = risk.evaluate_risk(*hand_case(n_dates=CFG.min_test_dates - 1), CFG)
    assert not result.checks["enough_dates"] and not result.reliable
    assert result.scorer == "vol_63"


def test_thin_and_one_class_dates_are_skipped():
    oos, labels, features = hand_case()
    dates = oos.index.get_level_values("date").unique()
    day = oos.index.get_level_values("date")
    labels.loc[day == dates[0], "high_vol"] = 0.0
    thin = (day == dates[1]) & (oos.index.get_level_values("ticker") >= "T09")
    result = risk.evaluate_risk(oos[~thin], labels, features, CFG)
    assert result.n_test_dates == 28
    assert not result.by_date.index.isin(dates[:2]).any()


def test_empty_oos():
    oos, labels, features = hand_case()
    result = risk.evaluate_risk(oos.iloc[:0], labels, features, CFG)
    assert result.n_test_dates == 0 and not result.reliable
    assert "VERDICT: RISK MODEL NOT PROVEN" in risk.format_risk(result, CFG, "yfinance")


def test_report_text(report):
    text = risk.format_risk(report, CFG, "synthetic", n_trials=4)
    assert text.startswith("SYNTHETIC DATA")
    assert "VERDICT: RISK MODEL PASSES (historical, out of sample)" in text
    hit = 100 * report.summary.loc["model", "hit_rate"]
    assert f"Of the stocks flagged, {hit:.0f} in 100" in text
    assert "Trials run so far: 4" in text and "not financial advice" in text
    assert "SYNTHETIC" not in risk.format_risk(report, CFG, "yfinance")


def test_top_fifth_matches_the_flags(report):
    table, used = report.by_fifth, report.summary.loc[report.scorer]
    assert list(table.index) == [1, 2, 3, 4, 5] and table.index.name == "fifth"
    assert list(table.columns) == ["n", "high_vol", "dropped"]
    assert table.loc[5, "high_vol"] == pytest.approx(used["hit_rate"])
    assert table.loc[5, "dropped"] == pytest.approx(used["drop_flagged"])
    assert table["n"].sum() > 0 and table["high_vol"].is_monotonic_increasing


def test_no_data_gives_empty_fifths():
    oos, labels, features = hand_case()
    table = risk.evaluate_risk(oos.iloc[:0], labels, features, CFG).by_fifth
    assert (table["n"] == 0).all() and table[["high_vol", "dropped"]].isna().all(axis=None)


def test_dropped_is_never_trained_on(planted):
    features, labels, calendar = planted
    other = labels.assign(dropped=1 - labels["dropped"])
    pd.testing.assert_frame_equal(
        risk.predict_risk(features, other, calendar, CFG),
        risk.predict_risk(features, labels, calendar, CFG),
    )


def test_current_risk_with_the_model(planted):
    features, labels, calendar = planted
    fitted = fit_final(features, labels, calendar, CFG, RISK_FEATURES, "high_vol")
    now = risk.current_risk(features, calendar, CFG, fitted)
    assert now.index.name == "ticker" and len(now) == 40
    assert list(now.dtypes.astype(str)) == ["float64", "boolean", "Int64"]
    X = rank_features(features.loc[[calendar[-1]]], RISK_FEATURES)
    np.testing.assert_allclose(now["risk_prob"], fitted.predict_proba(X)[:, 1])
    assert now["risk_flag"].sum() == 8
    assert ((now["risk_fifth"] == 5) == now["risk_flag"]).all()
    assert (
        now.loc[now["risk_flag"], "risk_prob"].min() > now.loc[~now["risk_flag"], "risk_prob"].max()
    )


def test_current_risk_falls_back_to_vol_63(planted):
    features, _, calendar = planted
    holed = features.copy()
    holed.loc[(calendar[-1], "SYN_001"), "range_21"] = np.nan
    now = risk.current_risk(holed, calendar, CFG, None)
    assert now["risk_prob"].isna().all()
    assert now.loc["SYN_001", "risk_flag"] is pd.NA
    vol = holed.loc[calendar[-1], "vol_63"].drop("SYN_001")
    expected = vol.rank(pct=True) > 0.8
    assert now["risk_flag"].drop("SYN_001").to_dict() == expected.to_dict()


def test_design_dates_and_the_ai_era_never_count():
    dates = pd.to_datetime(["2014-12-31", "2015-01-01", "2020-12-31", "2021-01-04", "2022-11-30"])
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "ticker"])
    oos = pd.DataFrame({"prob": 0.5, "fold": 0}, index=index)
    kept = risk.gate_rows(oos, Config()).index.get_level_values("date")
    assert list(kept) == [dates[0], dates[3]]
    assert len(risk.gate_rows(oos, CFG)) == len(oos)  # fake data has neither
