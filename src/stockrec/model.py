"""Ranked features, walk-forward splits and the classifiers."""

from typing import Literal, NamedTuple

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from stockrec.config import FEATURES, Config


class Fold(NamedTuple):
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex


def rows_on[Table: (pd.DataFrame, pd.Series)](table: Table, dates: pd.DatetimeIndex) -> Table:
    """The rows of a (date, ticker) table on `dates`."""
    return table[table.index.get_level_values("date").isin(dates)]


def rank_features(features: pd.DataFrame, columns: list[str] = FEATURES) -> pd.DataFrame:
    """Per-date percentile rank minus 0.5 of `columns`, for rows with no NaN."""
    complete = features[columns].dropna()
    return complete.groupby(level="date").rank(pct=True) - 0.5


def last_train_position(test_start: int, horizon: int, cfg: Config) -> int:
    """Last calendar position whose label ends more than `embargo` days before `test_start`."""
    return test_start - cfg.embargo - horizon - 2


def ai_era_start(calendar: pd.DatetimeIndex, cfg: Config) -> int:
    """First calendar position of the AI era; the calendar's length if there is none."""
    if cfg.ai_era_from is None:
        return len(calendar)
    return int(calendar.searchsorted(pd.Timestamp(cfg.ai_era_from)))


def _scoring_end(calendar: pd.DatetimeIndex, cfg: Config) -> int:
    """Calendar position where AI-era scoring stops: the sealed test, or the calendar's end."""
    if cfg.sealed is None:
        return len(calendar)
    return int(calendar.searchsorted(pd.Timestamp(cfg.sealed[0])))


def test_blocks(
    calendar: pd.DatetimeIndex, first: int, horizon: int, cfg: Config
) -> list[tuple[int, int, int]]:
    """(start, end, last training position) of each test block from position `first` on.

    No outcome in a block before the AI era reaches into it. The AI era is one last block,
    because nothing in it may train a model. It stops before the first outcome that reaches
    into the sealed test.
    """
    era = ai_era_start(calendar, cfg)
    spans = [
        (start, min(start + cfg.test_size, era - horizon - 1))
        for start in range(first, era, cfg.test_size)
    ]
    if era < len(calendar):
        spans.append((max(first, era), _scoring_end(calendar, cfg) - horizon - 1))
    return [
        (start, end, last_train_position(min(start, era), horizon, cfg))
        for start, end in spans
        if start < end
    ]


def final_train_dates(calendar: pd.DatetimeIndex, horizon: int, cfg: Config) -> pd.DatetimeIndex:
    """The dates that train today's model: every one before the AI era, thinned."""
    era = ai_era_start(calendar, cfg)
    end = len(calendar)
    if era < end:
        end = max(last_train_position(era, horizon, cfg) + 1, 0)
    return calendar[: end : cfg.train_step]


def walk_forward_splits(calendar: pd.DatetimeIndex, cfg: Config) -> list[Fold]:
    """Expanding-window folds, following "Split arithmetic" in the contract."""
    if cfg.test_size % cfg.horizon:
        raise ValueError("test_size must be a multiple of horizon")
    folds = []
    for start, end, last_train in test_blocks(calendar, cfg.min_train, cfg.horizon, cfg):
        test = range(start, end, cfg.horizon)
        train = range(0, max(last_train + 1, 0), cfg.train_step)
        if train:
            folds.append(Fold(calendar[list(train)], calendar[list(test)]))
    return folds


def build_model(name: Literal["logit", "hgb"] = "logit") -> Pipeline:
    """An unfitted pipeline with fixed hyperparameters."""
    if name == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(alpha=10, max_iter=1000))
    if name == "hgb":
        return make_pipeline(
            HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.05, max_iter=150, random_state=0
            )
        )
    raise ValueError(f"name must be 'logit' or 'hgb', not {name!r}")


def _fit(X: pd.DataFrame, y: pd.Series, dates: pd.DatetimeIndex, name: str) -> Pipeline:
    """Fit on the rows of `dates` that have a label."""
    rows = X.index.get_level_values("date").isin(dates) & y.notna()
    return build_model(name).fit(X[rows], y[rows])


def predict_oos(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    cfg: Config,
    model_name: str = "logit",
    columns: list[str] = FEATURES,
    target: str = "beat",
    saved: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Out-of-sample `prob` and `fold` for every complete row on the test dates.

    `saved` holds rows from an earlier call. Their folds are kept as they are, not refitted.
    """
    done = set() if saved is None else set(saved["fold"])
    folds = {
        number: fold
        for number, fold in enumerate(walk_forward_splits(calendar, cfg))
        if number not in done
    }
    used = calendar[:0].append([dates for fold in folds.values() for dates in fold])
    X = rank_features(rows_on(features, used), columns)  # ranks never depend on other dates
    y = labels[target].reindex(X.index)
    parts = [] if saved is None else [saved]
    for number, fold in folds.items():
        test = rows_on(X, fold.test_dates)
        trained = rows_on(y, fold.train_dates)
        if test.empty or trained.nunique() < 2:  # one class cannot be fitted
            continue
        model = _fit(X, y, fold.train_dates, model_name)
        prob = model.predict_proba(test)[:, 1]
        parts.append(pd.DataFrame({"prob": prob, "fold": number}, index=test.index))
    if not parts:
        return pd.DataFrame(index=X.index[:0], columns=["prob", "fold"]).astype(
            {"prob": "float64", "fold": "int64"}
        )
    return pd.concat(parts).astype({"prob": "float64", "fold": "int64"})


def training_rows(
    features: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    cfg: Config,
    columns: list[str] = FEATURES,
    horizon: int | None = None,
) -> pd.DataFrame:
    """Ranked inputs on the dates that train today's model."""
    dates = final_train_dates(calendar, horizon or cfg.horizon, cfg)
    return rank_features(rows_on(features, dates), columns)


def fit_final(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    cfg: Config,
    columns: list[str] = FEATURES,
    target: str = "beat",
) -> Pipeline:
    """Logit on every labelled row of the training dates."""
    X = training_rows(features, calendar, cfg, columns)
    y = labels[target].reindex(X.index)
    return build_model("logit").fit(X[y.notna()], y[y.notna()])
