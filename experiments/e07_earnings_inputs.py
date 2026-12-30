"""Experiment 7: add the usual earnings move and days since the last report."""

import pandas as pd

from stockrec.model import build_model
from stockrec.night import History, Version

NUMBER = 7


def earnings_ranks(history: History) -> pd.DataFrame:
    """Per-date ranks, centred on 0. A stock with no known report gets 0, the middle.

    Only stocks with a price that day are ranked. Some, such as UAL, filed reports, left the
    market and came back, and their return was not known. Filings start in August 2004.
    Dropping the rows before then would shrink the training data.
    """
    trading = history.features.index.isin(history.prices.index)
    known = history.features[["esize", "since"]].where(trading)
    ranks = known.groupby(level="date").rank(pct=True) - 0.5
    return ranks.fillna(0.0).add_suffix("_rank")


def logistic(X_train, y_train, X_test):
    """The current model's method."""
    return build_model("logit").fit(X_train, y_train).predict_proba(X_test)[:, 1]


def with_earnings(*names: str) -> Version:
    return Version(logistic, raw=names, new_inputs=earnings_ranks)


VERSIONS = {
    "both": with_earnings("esize_rank", "since_rank"),
    "usual_move": with_earnings("esize_rank"),
    "days_since": with_earnings("since_rank"),
}
