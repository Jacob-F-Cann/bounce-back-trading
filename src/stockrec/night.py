"""Fair comparison of a new model with the current one, for docs/NIGHT_RULES.md.

Everything here sees only a History, which holds nothing after its last day.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from stockrec import jump, risk
from stockrec.config import JUMP_FEATURES, RISK_FEATURES, Config
from stockrec.evaluate import auc_by_date, tstat
from stockrec.features import get_calendar, make_jump_labels, make_labels
from stockrec.model import rank_features, test_blocks

PERIODS = {  # first and last day of each period's test dates; None: from the start
    "design": (None, "2012-12-31"),
    "validation": ("2013-01-01", "2017-12-31"),
}
MIN_GAIN = 0.005  # AUC over the current model
MIN_TSTAT = 3.0
LOOKAHEAD_CUTS = (0.5, 0.75, 0.95)  # shares of the history to hide the rest after
RESULT_COLUMNS = ["rival", "auc_new", "auc_rival", "gain", "tstat"]


class History(NamedTuple):
    prices: pd.DataFrame
    earnings: pd.DataFrame
    calendar: pd.DatetimeIndex
    features: pd.DataFrame  # jump_features, sorted by date and ticker


@dataclass(frozen=True)
class Question:
    """One of the two questions the models already answer, and how its current model does so."""

    target: str
    inputs: list[str]
    rules: list[str]
    min_dates: int
    predict: Callable[..., pd.DataFrame]
    labels: Callable[[pd.DataFrame, Config], pd.DataFrame]
    horizon: Callable[[Config], int]


@dataclass(frozen=True)
class Version:
    """One model to try.

    `fit_predict(X_train, y_train, X_test)` returns a score per test row; higher means likelier.
    Rows are indexed by date and ticker, and sorted. `ranked` inputs are per-date ranks, by
    default those of the current model; `raw` inputs are used as they are. `new_inputs(history)`
    returns a (date, ticker) table with any inputs that `jump_features` lacks. `n_fits` is how
    many fits are averaged.
    """

    fit_predict: Callable[[pd.DataFrame, pd.Series, pd.DataFrame], np.ndarray]
    ranked: list[str] | None = None
    raw: tuple[str, ...] = ()
    new_inputs: Callable[[History], pd.DataFrame] | None = None
    n_fits: int = 1


JUMP = Question(
    target="jump",
    inputs=JUMP_FEATURES,
    rules=jump.RULES,
    min_dates=200,
    predict=jump.predict_jump,
    labels=lambda prices, cfg: make_jump_labels(
        prices, cfg.benchmark, cfg.jump_horizon, cfg.jump_size
    ),
    horizon=lambda cfg: cfg.jump_horizon,
)
RISK = Question(
    target="high_vol",
    inputs=RISK_FEATURES,
    rules=risk.RULES,
    min_dates=50,
    predict=risk.predict_risk,
    labels=lambda prices, cfg: make_labels(prices, cfg.benchmark, cfg.horizon),
    horizon=lambda cfg: cfg.horizon,
)


def make_history(
    prices: pd.DataFrame, earnings: pd.DataFrame, last_day: str | pd.Timestamp, cfg: Config
) -> History:
    """Prices, filings and inputs up to `last_day`. The cut comes before any calculation."""
    prices = prices[prices.index.get_level_values("date") <= last_day]
    earnings = earnings[earnings["date"] <= last_day]
    features = jump.jump_features(prices, earnings, cfg).sort_index()
    return History(prices, earnings, get_calendar(prices, cfg.benchmark), features)


def check_no_lookahead(version: Version, history: History, cfg: Config) -> None:
    """ValueError if a new input changes on past dates when later prices are hidden."""
    if version.new_inputs is None:
        return
    complete = version.new_inputs(history)
    for share in LOOKAHEAD_CUTS:
        last_day = history.calendar[int(len(history.calendar) * share)]
        earlier = make_history(history.prices, history.earnings, last_day, cfg)
        expected = version.new_inputs(earlier).sort_index()
        actual = complete.reindex(expected.index)
        same = np.isclose(actual.astype("float64"), expected.astype("float64"), equal_nan=True)
        if not same.all():
            names = ", ".join(expected.columns[~same.all(axis=0)])
            raise ValueError(f"these inputs use later data: {names}")


def _model_inputs(version: Version, question: Question, history: History) -> pd.DataFrame:
    """The version's complete input rows, sorted by date and ticker."""
    table = history.features
    if version.new_inputs is not None:
        table = table.join(version.new_inputs(history))
    ranked = rank_features(table, version.ranked or question.inputs)
    return ranked.join(table[list(version.raw)]).dropna().sort_index()


def _score_version(
    version: Version,
    question: Question,
    history: History,
    labels: pd.Series,
    dates: pd.DatetimeIndex,
    since: str | None,
    cfg: Config,
) -> pd.Series:
    """Walk-forward scores on `dates` from `since` on, trained like the current model."""
    X = _model_inputs(version, question, history)
    y = labels.reindex(X.index)
    days = X.index.get_level_values("date")
    positions = history.calendar.get_indexer(days)
    tested = days.isin(dates if since is None else dates[dates >= since])
    learnable = (positions % cfg.train_step == 0) & y.notna().to_numpy()
    first = history.calendar.get_loc(dates[0])
    parts = []
    for start, end, last_train in test_blocks(history.calendar, first, question.horizon(cfg), cfg):
        test = tested & (positions >= start) & (positions < end)
        train = learnable & (positions <= last_train)
        if test.any() and y[train].nunique() == 2:
            scores = version.fit_predict(X[train], y[train], X[test])
            parts.append(pd.Series(scores, index=X.index[test], dtype="float64"))
    if not parts:
        raise ValueError("the version scored no dates")
    scores = pd.concat(parts)
    if scores.isna().any():
        raise ValueError("the version returned missing scores")
    return scores


def _average_of_copies(
    question: Question, history: History, labels: pd.DataFrame, n_fits: int, cfg: Config
) -> pd.Series:
    """The current model averaged over fits that differ only in the order of their rows."""
    copies = [
        question.predict(
            history.features.sample(frac=1, random_state=seed), labels, history.calendar, cfg
        )["prob"]
        for seed in range(n_fits)
    ]
    return pd.concat(copies, axis=1).mean(axis=1)


def score_rivals(
    version: Version, question: Question, history: History, since: str | None, cfg: Config
) -> tuple[pd.DataFrame, list[str]]:
    """The scores of `new` and every rival with the outcome, on identical rows, and the rivals."""
    check_no_lookahead(version, history, cfg)
    labels = question.labels(history.prices, cfg)
    current = question.predict(history.features, labels, history.calendar, cfg)["prob"]
    dates = pd.DatetimeIndex(current.index.get_level_values("date").unique()).sort_values()
    new = _score_version(version, question, history, labels[question.target], dates, since, cfg)
    table = pd.DataFrame({"new": new}).join(current.rename("current"))
    rivals = ["current", *question.rules]
    if version.n_fits > 1:
        copies = _average_of_copies(question, history, labels, version.n_fits, cfg)
        table = table.join(copies.rename("current_averaged"))
        rivals.insert(1, "current_averaged")
    table = table.join(history.features[question.rules]).join(labels[question.target]).dropna()
    names = table.groupby(level="date")["new"].transform("size")
    return table[names >= cfg.min_names], rivals


def compare_rivals(daily: pd.DataFrame, rivals: list[str]) -> pd.DataFrame:
    """RESULT_COLUMNS for every rival, from the output of auc_by_date."""
    rows = []
    for rival in rivals:
        gain = daily["auc_new"] - daily[f"auc_{rival}"]
        aucs = daily["auc_new"].mean(), daily[f"auc_{rival}"].mean()
        rows.append([rival, *aucs, gain.mean(), tstat(gain)])
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def compare(
    version: Version, question: Question, history: History, since: str | None, cfg: Config
) -> tuple[pd.DataFrame, pd.DatetimeIndex]:
    """RESULT_COLUMNS for every rival, on identical rows, and the test dates used."""
    scores, rivals = score_rivals(version, question, history, since, cfg)
    daily = auc_by_date(scores, question.target, ["new", *rivals])
    return compare_rivals(daily, rivals), daily.index


def candidate_checks(
    validation: pd.DataFrame,
    n_dates: int,
    design_gain: float,
    question: Question,
    min_tstat: float = MIN_TSTAT,
) -> dict[str, bool]:
    """Every mark a candidate needs. Comparisons with NaN are False."""
    table = validation.set_index("rival")
    checks = {
        "enough_dates": bool(n_dates >= question.min_dates),
        "gains_on_design": bool(design_gain > 0),
    }
    for rival, row in table.iterrows():
        needed = MIN_GAIN if rival.startswith("current") else 0.0
        checks[f"beats_{rival}"] = bool(row["gain"] >= needed and row["tstat"] >= min_tstat)
    return checks
