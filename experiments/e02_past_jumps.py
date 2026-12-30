"""Experiment 2: add how many 5% days each stock had in the last 3 months and the last year."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from stockrec.config import JUMP_FEATURES, Config
from stockrec.features import wide_close
from stockrec.night import History, Version

NUMBER = 2


def past_jumps(history: History) -> pd.DataFrame:
    """Number of 5% days in the 63 and 252 trading days up to each date."""
    cfg = Config()
    stocks = history.features.index.unique("ticker")
    close = wide_close(history.prices, history.calendar)[stocks]
    moves = close.pct_change(fill_method=None).abs()
    jumps = (moves > cfg.jump_size).astype("float64").where(moves.notna())
    counts = {f"jumps_{days}": jumps.rolling(days).sum() for days in (63, 252)}
    return pd.DataFrame({name: table.stack(future_stack=True) for name, table in counts.items()})


def current_trees(X_train, y_train, X_test):
    """The current model's settings, from jump.py."""
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0
    )
    return model.fit(X_train, y_train).predict_proba(X_test)[:, 1]


def with_inputs(*names: str) -> Version:
    return Version(current_trees, ranked=[*JUMP_FEATURES, *names], new_inputs=past_jumps)


VERSIONS = {
    "both": with_inputs("jumps_63", "jumps_252"),
    "three_months": with_inputs("jumps_63"),
    "one_year": with_inputs("jumps_252"),
}
