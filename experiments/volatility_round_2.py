"""Round two of the volatility search: what made round one's leaders good, and more tuning.

Each change is made alone to round one's best model. The new settings are drawn around those
that did well, on the full list of inputs.
"""

from itertools import product

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from stockrec.model_search import Candidate
from stockrec.networks import SizeNetwork

GROUPS = ["sizes", "moves", "gaps", "own", "vix", "timing", "reports", "peers", "trend"]
UNTRIED = ["volume", "spy", "crowd", "seasons"]
TOP_FIFTH = 4  # the step of `level` that only the most volatile fifth passes
SETTINGS = {
    "learning_rate": 0.02,
    "max_iter": 900,
    "max_leaf_nodes": 8,
    "min_samples_leaf": 1500,
    "l2_regularization": 10.0,
    "max_features": 0.3,
    "early_stopping": False,
    "random_state": 0,
}
BEST = HistGradientBoostingClassifier(**SETTINGS)  # v1-boosted-08
draw = np.random.default_rng(22)


def pick(*options):
    return options[draw.integers(len(options))]


def inputs(groups: list[str]) -> str:
    return "+".join(["all", *groups])


FULL = inputs(GROUPS)


def boosted(number: int) -> Candidate:
    rate, trees = pick((0.03, 400), (0.02, 600), (0.02, 900), (0.01, 1200), (0.01, 1800))
    model = HistGradientBoostingClassifier(
        learning_rate=rate,
        max_iter=trees,
        max_leaf_nodes=pick(6, 8, 12, 16, 24),
        min_samples_leaf=pick(800, 1500, 3000),
        l2_regularization=pick(1.0, 10.0, 100.0),
        max_features=pick(0.15, 0.3, 0.6),
        early_stopping=False,
        random_state=0,
    )
    return Candidate(f"v2-boosted-{number:02}", model, FULL, "high_vol")


def network(number: int) -> Candidate:
    model = SizeNetwork(
        layers=pick((256, 128), (512, 256), (256, 128, 64)),
        activation="silu",
        dropout=pick(0.3, 0.5),
        weight_decay=pick(0.01, 0.1),
        learning_rate=pick(0.002, 0.004),
        passes=pick(8, 12, 16),
        batch=512,
        other_sizes=pick(0.0, 0.25, 0.5),
        step=TOP_FIFTH,
    )
    return Candidate(f"v2-network-{number:02}", model, FULL, "level")


# Luck: the same model with other random seeds.
CANDIDATES = [
    Candidate(f"v2-seed-{seed}", clone(BEST).set_params(random_state=seed), FULL, "high_vol")
    for seed in (1, 2)
]
# The target, with everything else the same.
CANDIDATES += [
    Candidate(f"v2-target-{target}", HistGradientBoostingRegressor(**SETTINGS), FULL, target)
    for target in ("size", "rank", "level")
]
# The inputs: one group left out, then one untried group added.
CANDIDATES += [
    Candidate(
        f"v2-without-{group}", BEST, inputs([name for name in GROUPS if name != group]), "high_vol"
    )
    for group in GROUPS
]
CANDIDATES += [
    Candidate(f"v2-with-{group}", BEST, inputs([*GROUPS, group]), "high_vol") for group in UNTRIED
]
CANDIDATES += [boosted(number) for number in range(12)]
CANDIDATES += [
    Candidate(
        f"v2-forest-{number:02}",
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=leaf,
            max_features=share,
            max_samples=0.5,
            bootstrap=True,
            random_state=0,
        ),
        FULL,
        "high_vol",
    )
    for number, (leaf, share) in enumerate(product((8, 20), (0.6, 0.9)))
]
CANDIDATES += [network(number) for number in range(8)]
