"""Round one of the volatility search: settings drawn at random for five kinds of model."""

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from stockrec.model import build_model
from stockrec.model_search import Candidate
from stockrec.networks import SizeNetwork

INPUTS = [
    "all",
    "all+sizes+moves+gaps+own+vix",
    "all+sizes+moves+gaps+own+vix+timing+reports+peers+trend",
]
TARGETS = ["high_vol", "size", "rank", "level"]
TOP_FIFTH = 4  # the step of `level` that only the most volatile fifth passes
draw = np.random.default_rng(21)


def pick(*options):
    return options[draw.integers(len(options))]


def boosted(number: int) -> Candidate:
    rate, trees = pick((0.05, 200), (0.03, 400), (0.02, 600), (0.02, 900))
    target = TARGETS[number % len(TARGETS)]
    kind = HistGradientBoostingRegressor
    if target == "high_vol":
        kind = HistGradientBoostingClassifier
    model = kind(
        learning_rate=rate,
        max_iter=trees,
        max_leaf_nodes=pick(4, 8, 16, 24),
        min_samples_leaf=pick(100, 300, 800, 1500),
        l2_regularization=pick(1.0, 10.0, 100.0),
        max_features=pick(0.15, 0.3, 0.6),
        early_stopping=False,
        random_state=0,
    )
    return Candidate(f"v1-boosted-{number:02}", model, pick(*INPUTS), target)


def forest(number: int) -> Candidate:
    target = ["high_vol", "rank"][number % 2]
    kind = ExtraTreesClassifier if target == "high_vol" else ExtraTreesRegressor
    model = kind(
        n_estimators=200,
        min_samples_leaf=pick(20, 50, 150),
        max_features=pick(0.3, 0.6),
        max_samples=0.5,
        bootstrap=True,
        random_state=0,
    )
    return Candidate(f"v1-forest-{number:02}", model, INPUTS[number % 3], target)


def linear(number: int) -> Candidate:
    curves = [SplineTransformer(n_knots=5, include_bias=False)] if number % 2 else []
    target = TARGETS[number // 2 % 3]
    strength = pick(0.001, 0.01, 0.1)
    last = Ridge(1 / strength)
    if target == "high_vol":
        last = LogisticRegression(C=strength, max_iter=2000)
    model = make_pipeline(*curves, StandardScaler(), last)
    return Candidate(f"v1-linear-{number:02}", model, INPUTS[number % 3], target)


def network(number: int) -> Candidate:
    model = SizeNetwork(
        layers=pick((64, 32), (128, 64), (256, 128)),
        activation="silu",
        dropout=pick(0.15, 0.3, 0.5),
        weight_decay=pick(0.01, 0.1),
        learning_rate=pick(0.001, 0.002, 0.004),
        passes=pick(4, 8, 16),
        batch=512,
        other_sizes=pick(0.25, 0.5, 1.0),
        step=TOP_FIFTH,
    )
    return Candidate(f"v1-network-{number:02}", model, INPUTS[number % 3], "level")


# The app's model on its own inputs, then the same model on every other list.
CANDIDATES = [
    Candidate(f"app-{number}", build_model("logit"), inputs, "high_vol")
    for number, inputs in enumerate(["risk", *INPUTS])
]
CANDIDATES += [boosted(number) for number in range(24)]
CANDIDATES += [forest(number) for number in range(6)]
CANDIDATES += [linear(number) for number in range(12)]
CANDIDATES += [network(number) for number in range(9)]
