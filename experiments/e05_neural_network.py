"""Experiment 5: a small neural network, averaged over five fixed seeds."""

import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stockrec.night import Version

NUMBER = 5
SEEDS = range(5)
PASSES = 20  # over the training rows; fixed, so that no rows are set aside to stop early


def fit_one(layers, seed, X_train, y_train, X_test):
    network = MLPClassifier(
        layers, alpha=0.001, batch_size=512, max_iter=PASSES, tol=0, random_state=seed
    )
    model = make_pipeline(StandardScaler(), network)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # PASSES is the intended end
        model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def network(*layers: int) -> Version:
    def fit_predict(X_train, y_train, X_test):
        jobs = (delayed(fit_one)(layers, seed, X_train, y_train, X_test) for seed in SEEDS)
        return np.mean(Parallel(n_jobs=len(SEEDS))(jobs), axis=0)

    return Version(fit_predict, n_fits=len(SEEDS))


VERSIONS = {
    "small": network(8),
    "medium": network(32),
    "two_layers": network(32, 16),
}
