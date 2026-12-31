"""Round five of the model search: trees, forests and networks tuned on the new inputs.

Round four's best inputs left out the sizes. The report dates and the peers helped most, so the
shorter lists keep those.
"""

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

from stockrec.model_search import Candidate
from stockrec.networks import SizeNetwork

INPUTS = [
    "all+timing+peers",
    "all+timing+peers+reports+moves+gaps",
    "all+timing+peers+reports+moves+gaps+volume+spy+crowd",
]
draw = np.random.default_rng(5)


def pick(*options):
    return options[draw.integers(len(options))]


def boosted(number: int) -> Candidate:
    rate, trees = pick((0.05, 200), (0.03, 400), (0.02, 600), (0.02, 900), (0.01, 1200))
    model = HistGradientBoostingClassifier(
        learning_rate=rate,
        max_iter=trees,
        max_leaf_nodes=pick(6, 8, 12, 16, 24),
        min_samples_leaf=pick(100, 300, 800, 1500),
        l2_regularization=pick(1.0, 10.0, 100.0),
        max_features=pick(0.15, 0.3, 0.5),
        early_stopping=False,
        random_state=0,
    )
    return Candidate(f"r5-boosted-{number:02}", model, pick(*INPUTS))


def forest(number: int) -> Candidate:
    model = ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=pick(20, 50),
        max_features=pick(0.5, 0.8),
        max_samples=0.5,
        bootstrap=True,
        random_state=0,
    )
    return Candidate(f"r5-forest-{number:02}", model, INPUTS[number % 3])


def network(number: int) -> Candidate:
    model = SizeNetwork(
        layers=pick((256, 128), (128, 64, 32), (256, 128, 64)),
        activation="silu",
        dropout=pick(0.15, 0.3, 0.5),
        weight_decay=pick(0.01, 0.1),
        learning_rate=pick(0.002, 0.004),
        passes=pick(8, 16),
        batch=pick(256, 512),
        other_sizes=pick(0.0, 0.25, 0.5),
    )
    return Candidate(f"r5-network-{number:02}", model, pick(*INPUTS), "level")


CANDIDATES = [boosted(number) for number in range(30)]
CANDIDATES += [forest(number) for number in range(3)]
CANDIDATES += [network(number) for number in range(18)]
# The app's own settings, to show what the inputs add without any tuning.
app = HistGradientBoostingClassifier(
    max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0
)
CANDIDATES.append(Candidate("r5-app", app, INPUTS[-1]))
