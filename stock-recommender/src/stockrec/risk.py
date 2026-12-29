"""Risk classifier: will a stock be among the most volatile names over the next month?"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from stockrec.config import RISK_FEATURES, Config
from stockrec.evaluate import (
    auc_by_date,
    check_lines,
    flag_top,
    in_ai_era,
    report_header,
    tstat,
)
from stockrec.model import predict_oos, rank_features

MIN_DROP_RATIO = 1.5  # flagged names must fall 10% this much more often than the rest
RULES = ["vol_63", "vol_252"]  # the simple rules the model has to beat
SCORERS = ["model", *RULES]
METRICS = ["auc", "gain_tstat", "hit_rate", "drop_flagged", "drop_rest"]
CAVEATS = """Caveats: today's universe only (survivorship bias).
This is a risk warning, not a return forecast. It is not financial advice."""


@dataclass(frozen=True)
class RiskReport:
    n_test_dates: int
    summary: pd.DataFrame
    by_date: pd.DataFrame
    chance: float
    checks: dict[str, bool]
    by_fifth: pd.DataFrame
    scored: pd.DataFrame  # the evaluated rows: one column per scorer, high_vol and dropped

    @property
    def reliable(self) -> bool:
        return all(self.checks.values())

    @property
    def scorer(self) -> str:
        return "model" if self.reliable else "vol_63"


def _fifths(scores: pd.Series) -> pd.Series:
    """1 (lowest) to 5 (highest) by the per-date percentile rank."""
    return np.ceil(scores.groupby(level="date").rank(pct=True) * 5 - 1e-9).astype("int64")


def _by_fifth(data: pd.DataFrame, scorer: str) -> pd.DataFrame:
    """Stock-dates and outcome rates (per-date means, averaged over dates) of each fifth."""
    fifth = _fifths(data[scorer]).rename("fifth")
    daily = data.groupby([fifth, data.index.get_level_values("date")])[["high_vol", "dropped"]]
    index = pd.RangeIndex(1, 6, name="fifth")
    out = daily.mean().groupby(level="fifth").mean().reindex(index)
    out.insert(0, "n", fifth.value_counts().reindex(index, fill_value=0))
    return out


def predict_risk(
    features, labels, calendar, cfg: Config, saved: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Out-of-sample probability of `high_vol`, in the oos schema. `saved`: see predict_oos."""
    return predict_oos(features, labels, calendar, cfg, "logit", RISK_FEATURES, "high_vol", saved)


def gate_rows(oos: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The test rows that count: before the AI era and outside the design dates."""
    counted = ~in_ai_era(oos, cfg)
    if cfg.risk_design is not None:
        dates = oos.index.get_level_values("date")
        first, last = cfg.risk_design
        counted &= (dates < first) | (dates > last)
    return oos[counted]


def _test_rows(oos, labels, features, cfg: Config) -> pd.DataFrame:
    """Scores and outcomes per stock-date, without thin and one-class dates."""
    data = oos[["prob"]].rename(columns={"prob": "model"})
    data = data.join(features[RULES]).join(labels[["high_vol", "dropped"]]).dropna()
    return data.groupby(level="date").filter(
        lambda day: len(day) >= cfg.min_names and day["high_vol"].nunique() == 2
    )


def _summarise(data: pd.DataFrame, daily: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row of METRICS per scorer; rates are per-date means averaged over dates."""
    summary = pd.DataFrame(index=SCORERS, columns=METRICS, dtype="float64")
    for name in SCORERS:
        flagged = flag_top(data[name], cfg)
        top = data[flagged].groupby(level="date")[["high_vol", "dropped"]].mean().mean()
        rest = data[~flagged].groupby(level="date")["dropped"].mean().mean()
        summary.loc[name, "auc"] = daily[f"auc_{name}"].mean()
        summary.loc[name, "hit_rate"] = top["high_vol"]
        summary.loc[name, "drop_flagged"] = top["dropped"]
        summary.loc[name, "drop_rest"] = rest
    for rule in RULES:
        summary.loc[rule, "gain_tstat"] = tstat(daily["auc_model"] - daily[f"auc_{rule}"])
    return summary


def _gate(n_dates: int, summary: pd.DataFrame, cfg: Config) -> dict[str, bool]:
    """The predeclared risk gate. Comparisons with NaN are False."""
    checks = {"enough_dates": n_dates >= cfg.min_test_dates}
    for rule in RULES:
        checks[f"beats_{rule}"] = bool(summary.loc[rule, "gain_tstat"] >= cfg.min_tstat)
    flagged = summary.loc["model", "drop_flagged"]
    rest = summary.loc["model", "drop_rest"]
    checks["drops_more"] = bool(flagged > 0 and flagged >= MIN_DROP_RATIO * rest)
    return checks


def evaluate_risk(oos, labels, features, cfg: Config) -> RiskReport:
    """Compare the model with ranking by past volatility, date by date."""
    data = _test_rows(oos, labels, features, cfg)
    daily = auc_by_date(data, "high_vol", SCORERS)
    summary = _summarise(data, daily, cfg)
    checks = _gate(len(daily), summary, cfg)
    chance = float(data["high_vol"].mean())
    by_fifth = _by_fifth(data, "model" if all(checks.values()) else "vol_63")
    return RiskReport(len(daily), summary, daily, chance, checks, by_fifth, data)


def _headline(report: RiskReport) -> list[str]:
    """The test window and the plain-language hit and fall rates."""
    table = report.summary
    used = table.loc[report.scorer]
    first, last = report.by_date.index[[0, -1]]
    return [
        f"Test dates: {report.n_test_dates}, from {first:%Y-%m-%d} to {last:%Y-%m-%d}.",
        f"Of the stocks flagged, {100 * used['hit_rate']:.0f} in 100 were among the most"
        f" volatile fifth over the next month (chance: {100 * report.chance:.0f} in 100).",
        f"{100 * used['drop_flagged']:.0f} in 100 fell 10% or more below the entry price,"
        f" against {100 * used['drop_rest']:.0f} in 100 of the rest.",
        f"Model AUC {table.loc['model', 'auc']:.3f}; 3-month volatility alone"
        f" {table.loc['vol_63', 'auc']:.3f}; 1-year {table.loc['vol_252', 'auc']:.3f}.",
        "",
    ]


def format_risk(report: RiskReport, cfg: Config, source: str, n_trials: int | None = None) -> str:
    """The risk report as markdown."""
    if report.reliable:
        verdict = "RISK MODEL PASSES (historical, out of sample)"
    else:
        verdict = "RISK MODEL NOT PROVEN; flags use the simple 3-month volatility rule"
    lines = report_header(source, verdict)
    if report.n_test_dates:
        lines += _headline(report)

    table = report.summary
    model = table.loc["model"]
    details = {
        "enough_dates": f"{report.n_test_dates} test dates, need {cfg.min_test_dates}",
        "drops_more": (
            f"flagged {model['drop_flagged']:.3f}, rest {model['drop_rest']:.3f},"
            f" need {MIN_DROP_RATIO:g} times as many"
        ),
    }
    for rule in RULES:
        gain = table.loc[rule, "gain_tstat"]
        details[f"beats_{rule}"] = f"AUC gain t = {gain:.2f}, need {cfg.min_tstat:.2f}"
    lines += check_lines(report.checks, details)
    lines += ["", "```", table.to_string(float_format="{:.4f}".format, na_rep="-"), "```", ""]
    if n_trials is not None:
        lines.append(f"Trials run so far: {n_trials}")
    return "\n".join([*lines, CAVEATS]) + "\n"


def current_risk(features, calendar, cfg: Config, model: Pipeline | None) -> pd.DataFrame:
    """Flags for the last date, from `model`, or from 3-month volatility if it is None."""
    today = features.loc[[calendar[-1]]]
    X = rank_features(today, RISK_FEATURES)  # rows with all risk features
    out = pd.DataFrame(index=today.index, columns=["risk_prob", "risk_flag", "risk_fifth"])
    out = out.astype({"risk_prob": "float64", "risk_flag": "boolean", "risk_fifth": "Int64"})
    if len(X):
        score = today.loc[X.index, "vol_63"]
        if model is not None:
            score = pd.Series(model.predict_proba(X)[:, 1], index=X.index)
            out.loc[X.index, "risk_prob"] = score
        out.loc[X.index, "risk_flag"] = flag_top(score, cfg)
        out.loc[X.index, "risk_fifth"] = _fifths(score)
    return out.droplevel("date")
