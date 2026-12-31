"""Round two of the model search: tuning a stronger neural network."""

import numpy as np

from stockrec.model_search import Candidate
from stockrec.networks import SizeNetwork

draw = np.random.default_rng(2)


def pick(*options):
    return options[draw.integers(len(options))]


def network(number: int) -> Candidate:
    model = SizeNetwork(
        layers=pick((32,), (128,), (64, 32), (128, 64), (128, 64, 32), (256, 128)),
        activation=pick("relu", "silu"),
        dropout=pick(0.0, 0.1, 0.25, 0.5),
        weight_decay=pick(0.0001, 0.01, 0.1, 1.0),
        learning_rate=pick(0.0003, 0.001, 0.003),
        passes=pick(2, 4, 8, 16),
        batch=pick(512, 2048),
        other_sizes=pick(0.0, 0.5, 1.0),
    )
    return Candidate(f"r2-network-{number:02}", model, pick("current", "market", "all"), "level")


CANDIDATES = [network(number) for number in range(48)]
