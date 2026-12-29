"""Jump warning: will a stock move 5% or more, either way, in one day next week?"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from stockrec.config import JUMP_FEATURES, Config
from stockrec.earnings import earnings_features
from stockrec.evaluate import auc_by_date, check_lines, flag_top, report_header, tstat
from stockrec.features import compute_features, get_calendar, wide_close
from stockrec.model import last_train_position, rank_features

RULES = ["vol_63", "hand2", "hand3", "hand_max"]  # the hand-made rules the model has to beat
SCORERS = ["model", *RULES]
METRICS = ["auc", "gain", "gain_tstat", "hit_rate", "rest_rate"]  # rates: top fifth and others
FALLBACK = "hand2"  # 3-month volatility, doubled when a filing is due
CAVEATS = """It says nothing about direction. Most of its power comes from volatility and the
earnings calendar. Today's universe only (survivorship bias). It is not financial advice."""


@dataclass(frozen=True)
class JumpReport:
    n_test_dates: int
    summary: pd.DataFrame
    by_date: pd.DataFrame
    chance: float
    checks: dict[str, bool]
    scored: pd.DataFrame  # the evaluated rows: one column per scorer, and jump

    @property
    def reliable(self) -> bool:
        return all(self.checks.values())

    @property
    def scorer(self) -> str:
        return "model" if self.reliable else FALLBACK


class JumpDrivers(NamedTuple):
    """What pushes today's model probabilities up or down, as SHAP values."""

    contributions: pd.DataFrame  # ticker x JUMP_FEATURES, in log-odds
    ranks: pd.DataFrame  # the inputs behind them: ticker x JUMP_FEATURES, -0.5 to 0.5
    baseline: float  # log-odds before any input is known; plus a row's sum, gives its log-odds


def jump_features(prices: pd.DataFrame, earnings: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """compute_features plus the earnings features, max5, due5size and the hand-made rules."""
    out = compute_features(prices, cfg.benchmark)
    out = out.join(earnings_features(prices, earnings, cfg.benchmark, cfg.jump_horizon))
    calendar = get_calendar(prices, cfg.benchmark)
    close = wide_close(prices, calendar).drop(columns=cfg.benchmark)
    returns = close.pct_change(fill_method=None)
    max5 = returns.abs().rolling(5).max() / returns.rolling(63).std()
    out["max5"] = max5.stack(future_stack=True).reindex(out.index)
    out["due5size"] = out["due5"] * out["esize"] / out["vol_63"]
    out["hand2"] = out["vol_63"] * (1 + out["due5"])
    out["hand3"] = out["vol_63"] * (1 + 2 * out["due5"])
    out["hand_max"] = np.maximum(2.5 * out["vol_63"] / np.sqrt(252), out["due5"] * out["esize"])
    return out.replace([np.inf, -np.inf], np.nan)


def _rows(features: pd.DataFrame, labels: pd.DataFrame, calendar: pd.DatetimeIndex):
    """Ranked inputs, label and calendar position of every complete, labelled row."""
    X = rank_features(features, JUMP_FEATURES)  # ranked before unlabelled rows are dropped
    y = labels["jump"].reindex(X.index)
    X, y = X[y.notna()], y[y.notna()]
    return X, y, calendar.get_indexer(X.index.get_level_values("date"))


def _fit(X: pd.DataFrame, y: pd.Series) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0
    )
    return model.fit(X, y)


def predict_jump(features, labels, calendar, cfg: Config) -> pd.DataFrame:
    """Walk-forward `prob` and `fold`, one test date a week, in the oos schema."""
    X, y, positions = _rows(features, labels, calendar)
    end = len(calendar) - cfg.jump_horizon - 1  # later labels are not observed yet
    tested = np.arange(cfg.min_train, end, cfg.jump_horizon)
    parts = [pd.DataFrame({"prob": 0.0, "fold": 0}, index=X.index[:0])]
    for fold, start in enumerate(range(cfg.min_train, end, cfg.test_size)):
        in_block = (tested >= start) & (tested < start + cfg.test_size)
        test = np.isin(positions, tested[in_block])
        last_train = last_train_position(start, cfg.jump_horizon, cfg)
        train = (positions <= last_train) & (positions % cfg.train_step == 0)
        if not test.any() or y[train].nunique() < 2:  # one class cannot be fitted
            continue
        prob = _fit(X[train], y[train]).predict_proba(X[test])[:, 1]
        parts.append(pd.DataFrame({"prob": prob, "fold": fold}, index=X.index[test]))
    return pd.concat(parts).astype({"prob": "float64", "fold": "int64"})


def _test_rows(oos, labels, features, cfg: Config) -> pd.DataFrame:
    """Scores and outcomes per stock-date from `jump_from` to `jump_to`, without thin dates."""
    data = oos[["prob"]].rename(columns={"prob": "model"})
    data = data.join(features[RULES]).join(labels["jump"]).dropna()
    dates = data.index.get_level_values("date")
    in_window = dates >= cfg.jump_from
    if cfg.jump_to is not None:
        in_window &= dates <= cfg.jump_to
    data = data[in_window]
    return data[data.groupby(level="date")["jump"].transform("size") >= cfg.min_names]


def _summarise(data: pd.DataFrame, daily: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """One row of METRICS per scorer. Rates pool all stock-dates; ties are split by order."""
    ranks = data[SCORERS].groupby(level="date").rank(pct=True, method="first")
    summary = pd.DataFrame(index=SCORERS, columns=METRICS, dtype="float64")
    for name in SCORERS:
        top = ranks[name] > 1 - cfg.top_frac
        summary.loc[name, "auc"] = daily[f"auc_{name}"].mean()
        summary.loc[name, "hit_rate"] = data["jump"][top].mean()
        summary.loc[name, "rest_rate"] = data["jump"][~top].mean()
    for rule in RULES:
        gain = daily["auc_model"] - daily[f"auc_{rule}"]
        summary.loc[rule, "gain"] = gain.mean()
        summary.loc[rule, "gain_tstat"] = tstat(gain)
    return summary


def evaluate_jump(oos, labels, features, cfg: Config) -> JumpReport:
    """Compare the model with the hand-made rules, date by date, from `jump_from` to `jump_to`."""
    data = _test_rows(oos, labels, features, cfg)
    daily = auc_by_date(data, "jump", SCORERS).astype("float64")
    summary = _summarise(data, daily, cfg)
    checks = {"enough_dates": len(daily) >= cfg.min_test_dates}
    for rule in RULES:  # comparisons with NaN are False
        checks[f"beats_{rule}"] = bool(summary.loc[rule, "gain_tstat"] >= cfg.jump_min_tstat)
    return JumpReport(len(daily), summary, daily, float(data["jump"].mean()), checks, data)


def fit_today(features, labels, calendar, cfg: Config) -> HistGradientBoostingClassifier:
    """The model for today's scores, trained on every labelled row of the training dates."""
    X, y, positions = _rows(features, labels, calendar)
    train = positions % cfg.train_step == 0
    return _fit(X[train], y[train])


def current_jump(
    features, calendar, cfg: Config, model: HistGradientBoostingClassifier | None
) -> pd.DataFrame:
    """Flags for the last date, from `model`, or from the fallback rule if it is None."""
    today = features.loc[[calendar[-1]]]
    X_today = rank_features(today, JUMP_FEATURES)
    out = pd.DataFrame(index=today.index, columns=["jump_prob", "jump_flag"])
    out = out.astype({"jump_prob": "float64", "jump_flag": "boolean"})
    if len(X_today):
        score = today.loc[X_today.index, FALLBACK]
        if model is not None:
            prob = model.predict_proba(X_today)[:, 1]
            score = pd.Series(prob, index=X_today.index)
            out.loc[X_today.index, "jump_prob"] = score
        out.loc[X_today.index, "jump_flag"] = flag_top(score, cfg)
    return out.droplevel("date")


def explain_jump(
    model: HistGradientBoostingClassifier, features: pd.DataFrame, calendar: pd.DatetimeIndex
) -> JumpDrivers:
    """SHAP values of `model` for every stock scored on the last date."""
    import shap  # here because it takes seconds to import and most commands never need it

    ranks = rank_features(features.loc[[calendar[-1]]], JUMP_FEATURES).droplevel("date")
    if ranks.empty:
        return JumpDrivers(ranks, ranks, float("nan"))
    explained = shap.TreeExplainer(model)(ranks)
    values = pd.DataFrame(explained.values, index=ranks.index, columns=JUMP_FEATURES)
    return JumpDrivers(values, ranks, float(np.ravel(explained.base_values)[0]))


def _headline(report: JumpReport, cfg: Config) -> list[str]:
    """The test window and the plain-language hit rates."""
    used = report.summary.loc[report.scorer]
    first, last = report.by_date.index[[0, -1]]
    return [
        f"Test dates: {report.n_test_dates}, from {first:%Y-%m-%d} to {last:%Y-%m-%d}.",
        f"Of the stocks flagged, {100 * used['hit_rate']:.0f} in 100 had a"
        f" {cfg.jump_size:.0%} day within a week, against {100 * used['rest_rate']:.0f}"
        " in 100 of the rest.",
        "",
    ]


def format_jump(report: JumpReport, cfg: Config, source: str, n_trials: int | None = None) -> str:
    """The jump report as markdown."""
    if report.reliable:
        verdict = "JUMP MODEL PASSES (historical, out of sample)"
    else:
        verdict = (
            "JUMP MODEL NOT PROVEN; flags use the simple rule"
            " (3-month volatility, doubled when a filing is due)"
        )
    lines = report_header(source, verdict)
    if report.n_test_dates:
        lines += _headline(report, cfg)

    table = report.summary
    details = {"enough_dates": f"{report.n_test_dates} test dates, need {cfg.min_test_dates}"}
    for rule in RULES:
        gain = table.loc[rule, "gain_tstat"]
        details[f"beats_{rule}"] = f"AUC gain t = {gain:.2f}, need {cfg.jump_min_tstat:.2f}"
    lines += check_lines(report.checks, details)
    lines += ["", "```", table.to_string(float_format="{:.4f}".format, na_rep="-"), "```", ""]
    if n_trials is not None:
        lines.append(f"Trials run so far: {n_trials}")
    return "\n".join([*lines, CAVEATS]) + "\n"
