"""Round one of the model search: settings drawn at random for six kinds of model."""

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from stockrec.model_search import Candidate

GROUPS = ["current", "market", "all"]
draw = np.random.default_rng(1)


def pick(*options):
    return options[draw.integers(len(options))]


def boosted(number: int) -> Candidate:
    rate, trees = pick((0.1, 100), (0.05, 150), (0.05, 300), (0.03, 400), (0.02, 600), (0.01, 800))
    settings = {
        "learning_rate": rate,
        "max_iter": trees,
        "max_leaf_nodes": pick(4, 8, 16, 31),
        "min_samples_leaf": pick(50, 200, 500, 1500),
        "l2_regularization": pick(0.0, 1.0, 10.0, 100.0),
        "max_features": pick(0.3, 0.6, 1.0),
        "early_stopping": False,
        "random_state": 0,
    }
    target = pick("jump", "level")
    kind = HistGradientBoostingClassifier if target == "jump" else HistGradientBoostingRegressor
    return Candidate(f"r1-boosted-{number:02}", kind(**settings), pick(*GROUPS), target)


def forest(number: int) -> Candidate:
    kind = pick(RandomForestClassifier, ExtraTreesClassifier)
    model = kind(
        n_estimators=200,
        min_samples_leaf=pick(20, 50, 150, 400),
        max_features=pick("sqrt", 0.5, 0.8),
        max_samples=0.5,
        bootstrap=True,
        random_state=0,
    )
    return Candidate(f"r1-forest-{number:02}", model, pick(*GROUPS))


def linear(number: int) -> Candidate:
    curves = [SplineTransformer(n_knots=pick(4, 6), include_bias=False)] if number % 2 else []
    target = pick("jump", "level")
    strength = pick(0.001, 0.01, 0.1, 1.0)
    last = (
        LogisticRegression(C=strength, max_iter=2000) if target == "jump" else Ridge(1 / strength)
    )
    model = make_pipeline(*curves, StandardScaler(), last)
    return Candidate(f"r1-linear-{number:02}", model, pick(*GROUPS), target)


def network(number: int) -> Candidate:
    layers = pick((16,), (64,), (32, 16), (64, 32), (64, 32, 16))
    model = MLPClassifier(
        layers,
        alpha=pick(0.001, 0.1, 1.0, 10.0),
        learning_rate_init=pick(0.0003, 0.001, 0.003),
        batch_size=512,
        max_iter=pick(3, 6, 12, 25),
        tol=0,
        random_state=0,
    )
    return Candidate(
        f"r1-network-{number:02}", make_pipeline(StandardScaler(), model), pick(*GROUPS)
    )


# The app's own settings, on each group of inputs.
app = HistGradientBoostingClassifier(
    max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0
)
CANDIDATES = [Candidate(f"app-{group}", app, group) for group in GROUPS]
CANDIDATES += [boosted(number) for number in range(48)]
CANDIDATES += [forest(number) for number in range(16)]
CANDIDATES += [linear(number) for number in range(16)]
CANDIDATES += [network(number) for number in range(24)]
