"""Experiment 9: logistic regression alone, on the current inputs."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from stockrec.model import build_model
from stockrec.night import Version

NUMBER = 9


def plain(X_train, y_train, X_test):
    """The project's own logistic regression."""
    return build_model("logit").fit(X_train, y_train).predict_proba(X_test)[:, 1]


def pairs(X_train, y_train, X_test):
    """The same inputs, and the product of every two of them."""
    products = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    model = make_pipeline(products, StandardScaler(), LogisticRegression(max_iter=1000))
    return model.fit(X_train, y_train).predict_proba(X_test)[:, 1]


VERSIONS = {"plain": Version(plain), "pairs": Version(pairs)}
