"""Round twelve of the model search: learn from every day, or learn the order within a date.

Refitted yearly. Three members of r11-blend, one of each kind, are the marks. The rest are those
three trained on every day, and networks that learn to rank the stocks of each date.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.base import clone

from stockrec.model_search import Candidate, load_candidates
from stockrec.networks import OrderNetwork

ROWS = 5  # times as many rows as with one training date in five
tried = {each.name: each for each in load_candidates(Path("experiments/search_round_11.py"))}
TREES, FOREST, NETWORK = MARKS = [
    tried[f"r11-{name}"] for name in ("boosted-27", "forest-00", "network-05")
]
draw = np.random.default_rng(12)


def pick(*options):
    return options[draw.integers(len(options))]


def every_day(old: Candidate, name: str, **settings) -> Candidate:
    model = clone(old.model).set_params(**settings)
    return replace(old, name=f"r12-daily-{name}", model=model, train_every=1)


def order(number: int) -> Candidate:
    model = OrderNetwork(
        layers=pick((128, 64), (256, 128), (256, 128, 64)),
        activation="silu",
        dropout=pick(0.15, 0.3, 0.5),
        weight_decay=pick(0.01, 0.1),
        learning_rate=pick(0.0005, 0.001, 0.002, 0.004),
        passes=pick(4, 8, 16),
        batch=pick(512, 1024),
        other_sizes=pick(0.0, 0.25, 1.0),
    )
    return replace(NETWORK, name=f"r12-order-{number:02}", model=model)


CANDIDATES = [*MARKS]
CANDIDATES += [
    every_day(TREES, "trees"),
    every_day(TREES, "trees-leaf", min_samples_leaf=ROWS * TREES.model.min_samples_leaf),
    every_day(FOREST, "forest"),
    every_day(FOREST, "forest-leaf", min_samples_leaf=ROWS * FOREST.model.min_samples_leaf),
    every_day(NETWORK, "network"),
    every_day(NETWORK, "network-passes", passes=-(-NETWORK.model.passes // ROWS)),
    replace(NETWORK, name="r12-order-same", model=OrderNetwork(**NETWORK.model.get_params())),
]
CANDIDATES += [order(number) for number in range(8)]
