"""Experiment 10: logistic regression whose inputs may bend."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from stockrec.night import Version

NUMBER = 10


def splines(knots: int) -> Version:
    """Each input becomes a smooth cubic curve with evenly spaced knots."""

    def fit_predict(X_train, y_train, X_test):
        curves = SplineTransformer(n_knots=knots, degree=3, include_bias=False)
        model = make_pipeline(curves, StandardScaler(), LogisticRegression(max_iter=1000))
        return model.fit(X_train, y_train).predict_proba(X_test)[:, 1]

    return Version(fit_predict)


VERSIONS = {"knots_4": splines(4), "knots_6": splines(6), "knots_10": splines(10)}
