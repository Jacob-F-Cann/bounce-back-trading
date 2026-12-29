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


def rank_features(features: pd.DataFrame, columns: list[str] = FEATURES) -> pd.DataFrame:
    """Per-date percentile rank minus 0.5 of `columns`, for rows with no NaN."""
    complete = features[columns].dropna()
    return complete.groupby(level="date").rank(pct=True) - 0.5


def last_train_position(test_start: int, horizon: int, cfg: Config) -> int:
    """Last calendar position whose label ends more than `embargo` days before `test_start`."""
    return test_start - cfg.embargo - horizon - 2


def walk_forward_splits(calendar: pd.DatetimeIndex, cfg: Config) -> list[Fold]:
    """Expanding-window folds, following "Split arithmetic" in the contract."""
    if cfg.test_size % cfg.horizon:
        raise ValueError("test_size must be a multiple of horizon")
    last_labelled = len(calendar) - cfg.horizon - 2  # p + 1 + horizon <= len - 1
    folds = []
    for start in range(cfg.min_train, len(calendar), cfg.test_size):
        end = min(start + cfg.test_size, last_labelled + 1)
        test = range(start, end, cfg.horizon)
        last_train = last_train_position(start, cfg.horizon, cfg)
        train = range(0, max(last_train + 1, 0), cfg.train_step)
        if test and train:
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
) -> pd.DataFrame:
    """Out-of-sample `prob` and `fold` for every complete row on the test dates."""
    X = rank_features(features, columns)
    y = labels[target].reindex(X.index)
    parts = []
    for number, fold in enumerate(walk_forward_splits(calendar, cfg)):
        test = X[X.index.get_level_values("date").isin(fold.test_dates)]
        trained = y[X.index.get_level_values("date").isin(fold.train_dates)]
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


def fit_final(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    cfg: Config,
    columns: list[str] = FEATURES,
    target: str = "beat",
) -> Pipeline:
    """Logit on all labelled rows, dates thinned by train_step."""
    X = rank_features(features, columns)
    return _fit(X, labels[target].reindex(X.index), calendar[:: cfg.train_step], "logit")


def explain(model: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Per-feature contribution (standardised value x coefficient). Logit only."""
    if not isinstance(model[-1], LogisticRegression):
        raise ValueError("explain supports the logit model only")
    values = model[0].transform(X[FEATURES]) * model[-1].coef_[0]
    return pd.DataFrame(values, index=X.index, columns=FEATURES)
