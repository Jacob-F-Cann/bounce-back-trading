"""Interest matching, the final ranking and the end-to-end pipeline."""

from dataclasses import dataclass, field
from typing import NamedTuple

import pandas as pd

from stockrec.config import FEATURES, JUMP_FEATURES, RISK_FEATURES, Config
from stockrec.evaluate import EvalReport, evaluate, in_ai_era
from stockrec.explain import Explainable, explainable, linear_values
from stockrec.features import (
    compute_features,
    get_calendar,
    make_jump_labels,
    make_labels,
)
from stockrec.jump import (
    JumpReport,
    current_jump,
    evaluate_jump,
    fit_today,
    jump_features,
    predict_jump,
)
from stockrec.model import fit_final, predict_oos, rank_features, training_rows
from stockrec.news import summarise_sentiment
from stockrec.past_scores import PastScores
from stockrec.reasons import write_reasons
from stockrec.risk import RiskReport, current_risk, evaluate_risk, predict_risk
from stockrec.risk import gate_rows as risk_gate_rows
from stockrec.screen import apply_screen
from stockrec.views import close_table


@dataclass(frozen=True)
class RunResult:
    source: str
    asof: pd.Timestamp
    report: EvalReport
    recommendations: pd.DataFrame
    risk: RiskReport
    jump: JumpReport | None = None


@dataclass(frozen=True)
class Analysis:
    """Everything slow. `features` and `screen` are the last date's rows, indexed by ticker."""

    source: str
    asof: pd.Timestamp
    report: EvalReport
    risk: RiskReport
    features: pd.DataFrame
    screen: pd.DataFrame
    today_risk: pd.DataFrame
    prob: pd.Series | None  # prob and contributions are None unless the model is in use
    contributions: pd.DataFrame | None
    jump: JumpReport | None = None  # jump and today_jump are None without earnings data
    today_jump: pd.DataFrame | None = None
    # Keyed by "report", "risk" and "jump". A model is explained even if it failed its gate.
    # Pass one to explain.explain for its SHAP values.
    explainable: dict[str, Explainable] = field(default_factory=dict)
    # The same tests on AI-era dates: a caution that never decides anything. May be empty.
    ai_era: dict[str, EvalReport | RiskReport | JumpReport] = field(default_factory=dict)
    ai_era_froth: pd.Series | None = None  # dist_sma_200 of each row of ai_era["jump"].scored


class Assessment(NamedTuple):
    """One model's finished gate and what it says today."""

    report: EvalReport | RiskReport | JumpReport
    ai_era: EvalReport | RiskReport | JumpReport | None
    today: pd.DataFrame | pd.Series | None
    explainable: Explainable


def interest_scores(
    prices: pd.DataFrame, watchlist: list[str], benchmark: str, window: int = 126
) -> pd.DataFrame:
    """Highest correlation of benchmark-excess daily returns with any watchlist ticker."""
    returns = close_table(prices, benchmark).pct_change(fill_method=None)
    excess = returns.sub(returns.pop(benchmark), axis=0).tail(window)
    watched = [t for t in dict.fromkeys(watchlist) if t in excess.columns]
    out = pd.DataFrame({"interest": 0.0, "similar_to": ""}, index=excess.columns.rename("ticker"))
    if watched:
        corr = excess.corr(min_periods=len(excess) // 2)[watched]  # needs half a window
        out["interest"] = corr.max(axis=1).clip(0, 1).fillna(0.0)
        out["similar_to"] = corr.fillna(-2.0).idxmax(axis=1).where(out["interest"] > 0, "")
        out.loc[watched, ["interest", "similar_to"]] = [1.0, ""]
    return out.astype({"interest": "float64", "similar_to": "str"})


def _score_names(screen_now, interest, tickers, cfg, prob) -> pd.DataFrame:
    """The columns that decide the order, for `tickers`; `rank` is filled in after sorting."""
    out = pd.DataFrame({"rank": pd.array([pd.NA] * len(tickers), dtype="Int64")}, index=tickers)
    out = out.join(interest).fillna({"interest": 0.0, "similar_to": ""})
    out["in_watchlist"] = (out["interest"] == 1) & (out["similar_to"] == "")
    out["passed"] = screen_now["passed"].reindex(tickers).astype(bool)
    score = screen_now["screen_score"] if prob is None else prob
    out["signal"] = score.reindex(tickers)[out["passed"]].astype("float64").rank(pct=True)
    out["signal_source"] = "screen" if prob is None else "model"
    out["prob_beat"] = float("nan") if prob is None else prob.reindex(tickers).where(out["passed"])
    weight = cfg.interest_weight if out["in_watchlist"].any() else 0.0
    out["final_score"] = (1 - weight) * out["signal"] + weight * out["interest"]
    return out


def _sentiment_columns(sentiment: pd.DataFrame | None, tickers: pd.Index) -> pd.DataFrame:
    """Sentiment for every ticker; names without news are "insufficient"."""
    columns = ["sentiment", "n_headlines", "sentiment_label"]
    news = pd.DataFrame(sentiment, columns=columns).reindex(tickers)
    return news.assign(
        sentiment=news["sentiment"].astype("float64"),
        n_headlines=news["n_headlines"].fillna(0).astype("int64"),
        sentiment_label=news["sentiment_label"].fillna("insufficient").astype("str"),
    )


def _warning_columns(
    risk: pd.DataFrame | None, jump: pd.DataFrame | None, tickers: pd.Index
) -> pd.DataFrame:
    """Risk columns always; jump columns only when there is a jump result."""
    flags = pd.DataFrame(risk, columns=["risk_prob", "risk_flag"]).reindex(tickers)
    out = flags.astype({"risk_prob": "float64", "risk_flag": "boolean"})
    if jump is not None:
        warnings = jump.reindex(tickers)
        out["jump_prob"] = warnings["jump_prob"].astype("float64")
        out["jump_flag"] = warnings["jump_flag"].astype("boolean")
    return out


def rank_candidates(
    features_now: pd.DataFrame,
    screen_now: pd.DataFrame,
    interest: pd.DataFrame,
    cfg: Config,
    prob: pd.Series | None = None,
    contributions: pd.DataFrame | None = None,
    sentiment: pd.DataFrame | None = None,
    risk: pd.DataFrame | None = None,
    jump: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The recommendations table. Sentiment and warnings are for display and never rank."""
    tickers = features_now.index.rename("ticker")
    out = _score_names(screen_now, interest, tickers, cfg, prob)
    out = out.join(_sentiment_columns(sentiment, tickers))
    out = out.join(_warning_columns(risk, jump, tickers))
    out["reasons"] = write_reasons(out, features_now, screen_now, cfg, contributions)
    out = out.sort_index().sort_values(["passed", "final_score"], ascending=False)
    out.loc[out["passed"], "rank"] = range(1, int(out["passed"].sum()) + 1)
    return out


def _today_ranks(features, calendar, columns: list[str]) -> pd.DataFrame:
    """The ranked inputs of every stock that can be scored on the last date."""
    return rank_features(features.loc[[calendar[-1]]], columns).droplevel("date")


def _split_eras(oos: pd.DataFrame, cfg: Config) -> pd.DataFrame | None:
    """The AI-era test rows, or None if there are none."""
    recent = oos[in_ai_era(oos, cfg)]
    return None if recent.empty else recent


class Monthly(NamedTuple):
    """The two one-month models, with the last date's features and screen."""

    returns: Assessment
    risk: Assessment
    features: pd.DataFrame
    screen: pd.DataFrame


def _assess_returns(features, labels, screen, calendar, cfg: Config, saved) -> Assessment:
    """The return gate, and today's chance of beating the benchmark if the model is in use."""
    oos = predict_oos(features, labels, calendar, cfg, "logit", saved=saved)
    report = evaluate(oos[~in_ai_era(oos, cfg)], labels, features, screen, cfg, "logit")
    recent = _split_eras(oos, cfg)
    if recent is not None:
        recent = evaluate(recent, labels, features, screen, cfg, "logit")

    model = fit_final(features, labels, calendar, cfg)
    X = _today_ranks(features, calendar, FEATURES)
    item = explainable(model, X, training_rows(features, calendar, cfg))
    today = None
    if report.has_edge and cfg.trust_return_model:
        today = pd.Series(model.predict_proba(X)[:, 1], index=X.index)
    return Assessment(report, recent, today, item)


def _assess_risk(features, labels, calendar, cfg: Config, saved) -> Assessment:
    """The risk gate and today's risk flags."""
    oos = predict_risk(features, labels, calendar, cfg, saved)
    report = evaluate_risk(risk_gate_rows(oos, cfg), labels, features, cfg)
    recent = _split_eras(oos, cfg)
    if recent is not None:
        recent = evaluate_risk(recent, labels, features, cfg)

    model = fit_final(features, labels, calendar, cfg, RISK_FEATURES, "high_vol")
    today = current_risk(features, calendar, cfg, model if report.reliable else None)
    past = training_rows(features, calendar, cfg, RISK_FEATURES)
    item = explainable(model, _today_ranks(features, calendar, RISK_FEATURES), past)
    return Assessment(report, recent, today, item)


def _assess_jumps(
    prices, earnings, calendar, cfg: Config, saved
) -> tuple[Assessment, pd.Series | None]:
    """The jump gate and today's jump flags, and how frothy each AI-era test row was."""
    features = jump_features(prices, earnings, cfg)
    labels = make_jump_labels(prices, cfg.benchmark, cfg.jump_horizon, cfg.jump_size)
    oos = predict_jump(features, labels, calendar, cfg, saved)
    report = evaluate_jump(oos[~in_ai_era(oos, cfg)], labels, features, cfg)
    recent, froth = _split_eras(oos, cfg), None
    if recent is not None:
        recent = evaluate_jump(recent, labels, features, cfg)
        froth = features["dist_sma_200"].reindex(recent.scored.index)

    model = fit_today(features, labels, calendar, cfg)
    today = current_jump(features, calendar, cfg, model if report.reliable else None)
    past = training_rows(features, calendar, cfg, JUMP_FEATURES, cfg.jump_horizon)
    item = explainable(model, _today_ranks(features, calendar, JUMP_FEATURES), past)
    return Assessment(report, recent, today, item), froth


def _assess_monthly(prices, calendar, cfg: Config, saved: dict) -> Monthly:
    """Both one-month models. Their large tables are freed before the jump model needs its own."""
    features = compute_features(prices, cfg.benchmark)
    labels = make_labels(prices, cfg.benchmark, cfg.horizon)
    screen = apply_screen(features, cfg)
    returns = _assess_returns(features, labels, screen, calendar, cfg, saved.get("report"))
    risk = _assess_risk(features, labels, calendar, cfg, saved.get("risk"))
    # Copies, because a view of one date would keep the whole table in memory.
    today = [table.xs(calendar[-1], level="date").copy() for table in (features, screen)]
    return Monthly(returns, risk, *today)


def score_past(
    prices: pd.DataFrame, cfg: Config, earnings: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Every model's scores on the test dates before the AI era, for past_scores.save."""
    calendar = get_calendar(prices, cfg.benchmark)
    features = compute_features(prices, cfg.benchmark)
    labels = make_labels(prices, cfg.benchmark, cfg.horizon)
    with_earnings = jump_features(prices, earnings, cfg)
    jump_labels = make_jump_labels(prices, cfg.benchmark, cfg.jump_horizon, cfg.jump_size)
    tables = {
        "report": predict_oos(features, labels, calendar, cfg, "logit"),
        "risk": predict_risk(features, labels, calendar, cfg),
        "jump": predict_jump(with_earnings, jump_labels, calendar, cfg),
    }
    return {name: oos[~in_ai_era(oos, cfg)] for name, oos in tables.items()}


def analyse(
    prices: pd.DataFrame,
    cfg: Config,
    source: str,
    earnings: pd.DataFrame | None = None,
    past: PastScores | None = None,
) -> Analysis:
    """Evaluate every model and score today's names. No watchlist and no news.

    With `past`, the tests before the AI era use its scores instead of refitting their models.
    """
    saved = past.tables if past else {}
    calendar = get_calendar(prices, cfg.benchmark)
    monthly = _assess_monthly(prices, calendar, cfg, saved)
    returns, risk = monthly.returns, monthly.risk
    jump, froth = None, None
    if earnings is not None and len(earnings):
        jump, froth = _assess_jumps(prices, earnings, calendar, cfg, saved.get("jump"))

    contributions = None
    if returns.today is not None:
        contributions = linear_values(returns.explainable.model, returns.explainable.today)
    assessed = {"report": returns, "risk": risk} | ({"jump": jump} if jump else {})
    return Analysis(
        source=source,
        asof=calendar[-1],
        report=returns.report,
        risk=risk.report,
        features=monthly.features,
        screen=monthly.screen,
        today_risk=risk.today,
        prob=returns.today,
        contributions=contributions,
        jump=jump.report if jump else None,
        today_jump=jump.today if jump else None,
        explainable={name: result.explainable for name, result in assessed.items()},
        ai_era={name: result.ai_era for name, result in assessed.items() if result.ai_era},
        ai_era_froth=froth,
    )


def recommend(
    analysis: Analysis,
    prices: pd.DataFrame,
    watchlist: list[str],
    cfg: Config,
    headlines: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Today's table for one watchlist. Cheap: nothing is fitted."""
    # Sentiment is display-only, so real runs include news from after the last price bar.
    news_end = analysis.asof if analysis.source == "synthetic" else pd.Timestamp.now(tz="UTC")
    news = None if headlines is None else summarise_sentiment(headlines, news_end, cfg)
    return rank_candidates(
        analysis.features,
        analysis.screen,
        interest_scores(prices, watchlist, cfg.benchmark),
        cfg,
        analysis.prob,
        analysis.contributions,
        news,
        analysis.today_risk,
        analysis.today_jump,
    )


def run_pipeline(
    prices: pd.DataFrame,
    watchlist: list[str],
    cfg: Config,
    source: str,
    headlines: pd.DataFrame | None = None,
    earnings: pd.DataFrame | None = None,
) -> RunResult:
    """Evaluate, then rank today's names. The model ranks only if it has an edge.

    The risk and jump flags are cautions only. They never change rank, signal or final_score.
    """
    analysis = analyse(prices, cfg, source, earnings)
    table = recommend(analysis, prices, watchlist, cfg, headlines)
    return RunResult(source, analysis.asof, analysis.report, table, analysis.risk, analysis.jump)
