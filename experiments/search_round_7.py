"""Round seven of the model search: is round six's gain more than luck, and does tuning add to it?

The old and new best trees are refitted with three other random seeds. Then new settings are
tried on the inputs that helped.
"""

from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier

from stockrec.model_search import Candidate, load_candidates

round_5 = load_candidates(Path("experiments/search_round_5.py"))
OLD = next(each for each in round_5 if each.name == "r5-boosted-27")
NEW_INPUTS = [f"{OLD.inputs}+trend+vix", f"{OLD.inputs}+own+trend+vix"]
draw = np.random.default_rng(7)


def pick(*options):
    return options[draw.integers(len(options))]


def reseeded(name: str, inputs: str, seed: int) -> Candidate:
    model = clone(OLD.model).set_params(random_state=seed)
    return Candidate(f"r7-{name}-seed-{seed}", model, inputs)


def boosted(number: int) -> Candidate:
    rate, trees = pick((0.03, 400), (0.02, 600), (0.02, 900), (0.01, 1200), (0.01, 1800))
    model = HistGradientBoostingClassifier(
        learning_rate=rate,
        max_iter=trees,
        max_leaf_nodes=pick(6, 8, 12, 16),
        min_samples_leaf=pick(300, 800, 1500, 3000),
        l2_regularization=pick(1.0, 10.0, 100.0),
        max_features=pick(0.1, 0.15, 0.3),
        early_stopping=False,
        random_state=0,
    )
    return Candidate(f"r7-boosted-{number:02}", model, pick(*NEW_INPUTS))


CANDIDATES = [reseeded("old", OLD.inputs, seed) for seed in (1, 2, 3)]
CANDIDATES += [reseeded("new", NEW_INPUTS[1], seed) for seed in (1, 2, 3)]
CANDIDATES += [boosted(number) for number in range(14)]
