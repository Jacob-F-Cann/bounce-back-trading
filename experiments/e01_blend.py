"""Experiment 1: average the ranks of the boosted trees and a logistic regression."""

from functools import partial

from sklearn.ensemble import HistGradientBoostingClassifier

from stockrec.model import build_model
from stockrec.night import Version

NUMBER = 1


def blend(X_train, y_train, X_test, tree_share):
    """Weighted average of each model's rank of the stocks, date by date."""
    # The current model's settings, from jump.py.
    trees = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0
    )
    score = 0.0
    for model, share in ((trees, tree_share), (build_model("logit"), 1 - tree_share)):
        chance = model.fit(X_train, y_train).predict_proba(X_test)[:, 1]
        column = X_test.assign(chance=chance)["chance"]
        score = score + share * column.groupby(level="date").rank(pct=True)
    return score


VERSIONS = {
    "equal": Version(partial(blend, tree_share=0.5), n_fits=2),
    "mostly_trees": Version(partial(blend, tree_share=0.75), n_fits=2),
    "mostly_logistic": Version(partial(blend, tree_share=0.25), n_fits=2),
}
