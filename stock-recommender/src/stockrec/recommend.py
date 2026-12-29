"""Interest matching, the final ranking and the end-to-end pipeline."""

from dataclasses import dataclass

import pandas as pd

from stockrec.config import Config
from stockrec.evaluate import EvalReport, evaluate
from stockrec.features import (
    compute_features,
    get_calendar,
    make_jump_labels,
    make_labels,
)
from stockrec.jump import (
    JumpDrivers,
    JumpReport,
    current_jump,
    evaluate_jump,
    explain_jump,
    fit_today,
    jump_features,
    predict_jump,
)
from stockrec.model import explain, fit_final, predict_oos, rank_features
from stockrec.news import summarise_sentiment
from stockrec.reasons import write_reasons
from stockrec.risk import RiskReport, current_risk, evaluate_risk, predict_risk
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
    prob: pd.Series | None  # prob and contributions are None unless the model has an edge
    contributions: pd.DataFrame | None
    jump: JumpReport | None = None  # jump and today_jump are None without earnings data
    today_jump: pd.DataFrame | None = None
    jump_drivers: JumpDrivers | None = None  # also None if the jump model failed its gate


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


def _score_returns(features, labels, calendar, cfg: Config) -> tuple[pd.Series, pd.DataFrame]:
    """Today's probability of beating the benchmark and what drives it. Needs an edge."""
    model = fit_final(features, labels, calendar, cfg)
    X = rank_features(features.loc[[calendar[-1]]]).droplevel("date")
    prob = pd.Series(model.predict_proba(X)[:, 1], index=X.index)
    return prob, explain(model, X)


def _assess_risk(features, labels, calendar, cfg: Config) -> tuple[RiskReport, pd.DataFrame]:
    """The risk gate's report and today's risk flags."""
    oos = predict_risk(features, labels, calendar, cfg)
    # Dates used to design the risk model must not help it pass its own gate.
    oos = oos[oos.index.get_level_values("date") >= cfg.risk_from]
    report = evaluate_risk(oos, labels, features, cfg)
    return report, current_risk(features, labels, calendar, cfg, report)


def _assess_jumps(
    prices, earnings, calendar, cfg: Config
) -> tuple[JumpReport, pd.DataFrame, JumpDrivers | None]:
    """The jump gate's report, today's jump flags and what drives them."""
    features = jump_features(prices, earnings, cfg)
    labels = make_jump_labels(prices, cfg.benchmark, cfg.jump_horizon, cfg.jump_size)
    oos = predict_jump(features, labels, calendar, cfg)
    report = evaluate_jump(oos, labels, features, cfg)
    model = drivers = None
    if report.reliable:
        model = fit_today(features, labels, calendar, cfg)
        drivers = explain_jump(model, features, calendar)
    return report, current_jump(features, calendar, cfg, model), drivers


def analyse(
    prices: pd.DataFrame, cfg: Config, source: str, earnings: pd.DataFrame | None = None
) -> Analysis:
    """Evaluate every model and score today's names. No watchlist and no news."""
    features = compute_features(prices, cfg.benchmark)
    labels = make_labels(prices, cfg.benchmark, cfg.horizon)
    screen = apply_screen(features, cfg)
    calendar = get_calendar(prices, cfg.benchmark)
    asof = calendar[-1]

    oos = predict_oos(features, labels, calendar, cfg, "logit")
    report = evaluate(oos, labels, features, screen, cfg, "logit")
    prob = contributions = None
    if report.has_edge:
        prob, contributions = _score_returns(features, labels, calendar, cfg)

    risk_report, today_risk = _assess_risk(features, labels, calendar, cfg)
    jump_report = today_jump = drivers = None
    if earnings is not None and len(earnings):
        jump_report, today_jump, drivers = _assess_jumps(prices, earnings, calendar, cfg)

    return Analysis(
        source=source,
        asof=asof,
        report=report,
        risk=risk_report,
        features=features.xs(asof, level="date"),
        screen=screen.xs(asof, level="date"),
        today_risk=today_risk,
        prob=prob,
        contributions=contributions,
        jump=jump_report,
        today_jump=today_jump,
        jump_drivers=drivers,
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
