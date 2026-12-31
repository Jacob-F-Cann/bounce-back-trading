"""Experiment 4: add the benchmark's own volatility, unranked."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from stockrec.features import wide_close
from stockrec.night import History, Version

NUMBER = 4


def market_volatility(history: History) -> pd.DataFrame:
    """The benchmark's yearly volatility over 21 and 63 trading days, repeated for every stock."""
    close = wide_close(history.prices, history.calendar)
    benchmark = close.columns.difference(history.features.index.unique("ticker"))
    returns = close[benchmark].squeeze(axis=1).pct_change(fill_method=None)
    dates = history.features.index.get_level_values("date")
    volatility = {
        f"market_vol_{days}": (returns.rolling(days).std() * np.sqrt(252)).loc[dates].to_numpy()
        for days in (21, 63)
    }
    return pd.DataFrame(volatility, index=history.features.index)


def current_trees(X_train, y_train, X_test):
    """The current model's settings, from jump.py."""
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0
    )
    return model.fit(X_train, y_train).predict_proba(X_test)[:, 1]


def with_market(*names: str) -> Version:
    return Version(current_trees, raw=names, new_inputs=market_volatility)


VERSIONS = {
    "one_month": with_market("market_vol_21"),
    "three_months": with_market("market_vol_63"),
    "both": with_market("market_vol_21", "market_vol_63"),
}
