from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stockrec import reasons, recommend
from stockrec.features import compute_features
from stockrec.recommend import analyse, interest_scores, rank_candidates, run_pipeline
from stockrec.recommend import recommend as rerank
from stockrec.screen import apply_screen
from stockrec.synthetic import BENCHMARK, CONFIG, make_earnings, make_headlines, make_prices

CFG = CONFIG
WATCH = ["SYN_001", "SYN_002", "SYN_003"]


@pytest.fixture(scope="module")
def prices():
    return make_prices("signal")


@pytest.fixture(scope="module")
def model_run(prices):
    return run_pipeline(prices, WATCH, CFG, "synthetic")


@pytest.fixture(scope="module")
def now(prices):
    features = compute_features(prices, BENCHMARK)
    asof = features.index.get_level_values("date").max()
    screen = apply_screen(features, CFG)
    return features.xs(asof, level="date"), screen.xs(asof, level="date")


def test_signal_data_ranks_with_the_model(model_run):
    table = model_run.recommendations
    assert model_run.report.has_edge
    assert (table["signal_source"] == "model").all()
    assert table.loc[table["passed"], "prob_beat"].between(0, 1).all()
    assert table.loc[~table["passed"], "prob_beat"].isna().all()
    n = int(table["passed"].sum())
    assert table["rank"].iloc[:n].tolist() == list(range(1, n + 1))
    assert table["rank"].dtype == "Int64" and table["n_headlines"].dtype == "int64"
    assert table["reasons"].str.contains("model: ").any()
    assert table["reasons"].map(lambda r: len(r.split("; "))).max() <= 6


def test_no_edge_falls_back_to_the_screen(prices, now, monkeypatch):
    real = recommend.evaluate

    def no_edge(*args):
        report = real(*args)
        return replace(report, checks=dict.fromkeys(report.checks, False))

    monkeypatch.setattr(recommend, "evaluate", no_edge)
    analysis = analyse(prices, CFG, "synthetic")  # the failed model is explained, never used
    assert analysis.prob is None and analysis.contributions is None
    assert "report" in analysis.explanations
    cfg = replace(CFG, interest_weight=0.0)
    table = run_pipeline(prices, WATCH, cfg, "synthetic").recommendations
    assert (table["signal_source"] == "screen").all()
    assert table["prob_beat"].isna().all()
    passed = table[table["passed"]]
    score = now[1].loc[passed.index, "screen_score"]
    assert score.is_monotonic_decreasing
    assert passed["reasons"].str.contains("in top").any()


def test_sentiment_changes_no_rank_or_score(prices, now):
    interest = interest_scores(prices, WATCH, BENCHMARK)
    tickers = now[0].index
    bad = pd.DataFrame(
        {"sentiment": -0.9, "n_headlines": 5, "sentiment_label": "negative"}, index=tickers
    )
    plain = rank_candidates(*now, interest, CFG)
    with_news = rank_candidates(*now, interest, CFG, sentiment=bad)
    columns = ["rank", "signal", "final_score"]
    pd.testing.assert_frame_equal(plain[columns], with_news[columns])
    assert with_news["reasons"].str.contains("caution: negative").all()
    assert (plain["sentiment_label"] == "insufficient").all()


def test_tickers_without_headlines_are_insufficient(prices):
    headlines = make_headlines(["SYN_001"], pd.Timestamp("2024-12-31"), seed=1)
    table = run_pipeline(prices, WATCH, CFG, "synthetic", headlines).recommendations
    assert table["n_headlines"].dtype == "int64"
    assert table.loc["SYN_010", "n_headlines"] == 0
    assert table.loc["SYN_010", "sentiment_label"] == "insufficient"


def test_interest_scores(prices):
    copy = prices.xs("SYN_001", level="ticker", drop_level=False).rename(
        index={"SYN_001": "COPY"}, level="ticker"
    )
    noise = np.random.default_rng(0).normal(0, 0.001, len(copy))
    copy = copy.assign(close=copy["close"] * (1 + noise))
    both = pd.concat([prices, copy]).sort_index()

    scores = interest_scores(both, ["SYN_001", "SYN_002", "NOPE"], BENCHMARK)
    assert scores.loc["COPY", "interest"] > 0.9
    assert scores.loc["COPY", "similar_to"] == "SYN_001"
    assert scores.loc["SYN_001", ["interest", "similar_to"]].tolist() == [1.0, ""]
    assert scores["interest"].between(0, 1).all()
    assert BENCHMARK not in scores.index

    for watchlist in ([], ["NOPE"]):
        empty = interest_scores(prices, watchlist, BENCHMARK)
        assert (empty["interest"] == 0).all() and (empty["similar_to"] == "").all()


def test_empty_watchlist_scores_are_the_signal(prices, now):
    table = rank_candidates(*now, interest_scores(prices, [], BENCHMARK), CFG)
    pd.testing.assert_series_equal(table["signal"], table["final_score"], check_names=False)
    assert not table["in_watchlist"].any()


def test_screened_out_names_keep_a_reason(prices, now):
    features, screen = now[0].copy(), now[1].copy()
    features.loc["SYN_001", "vol_63"] = 0.95
    screen.loc["SYN_001", ["pass_volatility", "passed"]] = False
    screen.loc["SYN_002", ["pass_history", "passed"]] = False
    interest = interest_scores(prices, WATCH, BENCHMARK)
    table = rank_candidates(features, screen, interest, CFG)
    assert pd.isna(table.loc["SYN_001", "rank"])
    assert "failed volatility: 95% > 80%" in table.loc["SYN_001", "reasons"]
    assert "not enough price history" in table.loc["SYN_002", "reasons"]
    out = table.index[~table["passed"]]
    assert list(table.index[-len(out) :]) == list(out)


def test_nothing_passing_does_not_raise(prices):
    cfg = replace(CFG, min_dollar_vol=1e18)
    table = run_pipeline(prices, WATCH, cfg, "synthetic").recommendations
    assert table["rank"].isna().all() and not table["passed"].any()
    assert table["reasons"].str.contains("failed liquidity").any()


def test_weak_matches_are_not_called_similar(model_run):
    table = model_run.recommendations
    weak = table[(table["interest"] < reasons.MIN_CORR) & ~table["in_watchlist"]]
    assert len(weak) and not weak["reasons"].str.contains("moves like").any()


def test_real_runs_count_news_after_the_last_price_bar(prices):
    now = pd.Timestamp.now(tz="UTC")
    news = make_headlines(WATCH, now).assign(published=now - pd.Timedelta(hours=1))
    counts = {
        source: run_pipeline(prices, WATCH, CFG, source, news).recommendations["n_headlines"].sum()
        for source in ("synthetic", "yfinance")
    }
    assert counts == {"synthetic": 0, "yfinance": len(news)}


MODEL_CAUTION = "caution: likely to be among the most volatile fifth"
RULE_CAUTION = "caution: high recent volatility (simple rule)"


@pytest.fixture(scope="module")
def risk_prices():
    return make_prices("risk")


def test_risk_changes_no_rank_or_score(prices, now):
    interest = interest_scores(prices, WATCH, BENCHMARK)
    tickers = now[0].index
    plain = rank_candidates(*now, interest, CFG)
    assert plain["risk_prob"].isna().all() and plain["risk_flag"].isna().all()
    assert plain["risk_prob"].dtype == "float64" and plain["risk_flag"].dtype == "boolean"
    assert not plain["reasons"].str.contains("caution:").any()
    columns = ["rank", "signal", "final_score"]
    for flag in (True, False):
        frame = pd.DataFrame({"risk_prob": 0.9, "risk_flag": flag}, index=tickers)
        table = rank_candidates(*now, interest, CFG, risk=frame.astype({"risk_flag": "boolean"}))
        assert list(table.index) == list(plain.index)
        pd.testing.assert_frame_equal(plain[columns], table[columns])
        assert (table["reasons"].str.contains(MODEL_CAUTION) == flag).all()


def test_synthetic_risk_run_flags_with_the_model(risk_prices):
    result = run_pipeline(risk_prices, WATCH, CFG, "synthetic")
    table = result.recommendations
    assert result.risk.reliable
    assert table["risk_prob"].dropna().between(0, 1).all()
    flagged = table["risk_flag"].fillna(False)
    assert flagged.any()
    assert table.loc[flagged, "reasons"].str.contains(MODEL_CAUTION).all()
    assert not table.loc[~flagged, "reasons"].str.contains(MODEL_CAUTION).any()


def test_failed_risk_gate_uses_the_simple_rule(risk_prices, monkeypatch):
    real = recommend.evaluate_risk

    def failed(*args):
        report = real(*args)
        return replace(report, checks=dict.fromkeys(report.checks, False))

    monkeypatch.setattr(recommend, "evaluate_risk", failed)
    table = run_pipeline(risk_prices, WATCH, CFG, "synthetic").recommendations
    features = compute_features(risk_prices, BENCHMARK)
    vol = features.xs(features.index[-1][0], level="date")["vol_63"].dropna()
    expected = set(vol.index[vol.rank(pct=True) > 1 - CFG.top_frac])
    flagged = table["risk_flag"].fillna(False)
    assert table["risk_prob"].isna().all()
    assert expected and set(table.index[flagged]) == expected
    assert table.loc[flagged, "reasons"].str.contains(RULE_CAUTION, regex=False).all()


def test_incomplete_risk_features_give_no_flag(risk_prices):
    prices = risk_prices.copy()  # SYN_010 lists too late for a full year of returns
    dates = prices.index.get_level_values("date")
    late = dates.unique()[-100]
    prices = prices[(prices.index.get_level_values("ticker") != "SYN_010") | (dates >= late)]
    table = run_pipeline(prices, WATCH, CFG, "synthetic").recommendations
    assert pd.isna(table.loc["SYN_010", "risk_flag"])
    assert pd.isna(table.loc["SYN_010", "risk_prob"])
    assert "volatil" not in table.loc["SYN_010", "reasons"]


def test_six_reasons_keep_both_cautions(prices, now):
    features, screen = now[0].copy(), now[1].copy()
    screen.loc["SYN_001", ["pass_liquidity", "pass_volatility", "pass_drawdown", "passed"]] = False
    tickers = features.index
    bad = pd.DataFrame(
        {"sentiment": -0.9, "n_headlines": 5, "sentiment_label": "negative"}, index=tickers
    )
    flags = pd.DataFrame({"risk_prob": 0.9, "risk_flag": True}, index=tickers)
    interest = interest_scores(prices, WATCH, BENCHMARK)
    table = rank_candidates(features, screen, interest, CFG, sentiment=bad, risk=flags)
    reasons = table.loc["SYN_001", "reasons"].split("; ")
    assert len(reasons) == 6
    assert "caution: negative recent headlines" in reasons
    assert any(r.startswith(MODEL_CAUTION) for r in reasons)


def test_the_ai_era_is_reported_but_decides_nothing(jump_prices):
    filed = make_earnings(jump_prices)
    cfg = replace(CFG, ai_era_from="2025-09-01")
    analysis = analyse(jump_prices, cfg, "synthetic", filed)
    assert set(analysis.ai_era) == set(analysis.explanations) == {"report", "risk", "jump"}
    for name, recent in analysis.ai_era.items():
        gate = getattr(analysis, name)
        assert gate.by_date.index.max() < pd.Timestamp("2025-09-01") <= recent.by_date.index.min()
    assert analysis.ai_era_froth.index.equals(analysis.ai_era["jump"].scored.index)
    dates = jump_prices.index.get_level_values("date")
    alone = analyse(jump_prices[dates < "2025-09-01"], CFG, "synthetic", filed)
    pd.testing.assert_frame_equal(alone.jump.summary, analysis.jump.summary)
    assert alone.ai_era == {}


def test_analyse_then_recommend_equals_run_pipeline(prices, model_run, monkeypatch):
    analysis = analyse(prices, CFG, "synthetic")
    assert analysis.asof == model_run.asof and analysis.jump is analysis.today_jump is None

    def never(*args):
        raise AssertionError("nothing may be refitted")

    for name in ("predict_oos", "predict_risk", "fit_final"):
        monkeypatch.setattr(recommend, name, never)
    table = rerank(analysis, prices, WATCH, CFG)
    pd.testing.assert_frame_equal(table, model_run.recommendations)
    other = rerank(analysis, prices, ["SYN_009"], CFG)
    assert other.loc["SYN_009", "in_watchlist"] and not other.loc["SYN_001", "in_watchlist"]


JUMP_TEXT = "caution: likely to move 5% or more in a day next week"


@pytest.fixture(scope="module")
def jump_prices():
    return make_prices("jump")


@pytest.fixture(scope="module")
def jump_run(jump_prices):
    return run_pipeline(jump_prices, WATCH, CFG, "synthetic", earnings=make_earnings(jump_prices))


def test_jump_warning_changes_no_rank(jump_prices, jump_run):
    plain = run_pipeline(jump_prices, WATCH, CFG, "synthetic")
    table = jump_run.recommendations
    assert jump_run.jump.reliable and plain.jump is None
    assert "jump_flag" not in plain.recommendations
    assert not plain.recommendations["reasons"].str.contains(JUMP_TEXT).any()
    assert list(table.index) == list(plain.recommendations.index)
    columns = ["rank", "signal", "final_score", "risk_flag"]
    pd.testing.assert_frame_equal(table[columns], plain.recommendations[columns])
    assert table["jump_prob"].dtype == "float64" and table["jump_flag"].dtype == "boolean"
    flagged = table["jump_flag"].fillna(False)
    assert flagged.sum() == 8 and table["jump_prob"].dropna().between(0, 1).all()
    assert (table["reasons"].str.contains(JUMP_TEXT) == flagged).all()
    assert f"{JUMP_TEXT} (simple rule)" not in "".join(table["reasons"])


def test_empty_earnings_give_no_jump_output(prices):
    none = make_earnings(prices).iloc[:0]
    result = run_pipeline(prices, WATCH, CFG, "synthetic", earnings=none)
    assert result.jump is None and "jump_prob" not in result.recommendations


def test_a_passing_return_model_ranks_only_if_trusted(prices):
    trusted = analyse(prices, CFG, "synthetic")
    held = analyse(prices, replace(CFG, trust_return_model=False), "synthetic")
    assert trusted.report.has_edge and trusted.prob is not None
    assert held.report.has_edge and held.prob is None and held.contributions is None
    pd.testing.assert_frame_equal(trusted.report.summary, held.report.summary)
