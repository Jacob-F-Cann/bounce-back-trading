"""Round three of the model search: the neural network, around the best settings of round two.

Round two's best networks were wide, had high learning rates and trained for longer. Every
setting here goes further that way.
"""

import numpy as np

from stockrec.model_search import Candidate
from stockrec.networks import SizeNetwork

draw = np.random.default_rng(3)


def pick(*options):
    return options[draw.integers(len(options))]


def network(number: int) -> Candidate:
    model = SizeNetwork(
        layers=pick((256, 128), (128, 64, 32), (256, 128, 64), (512, 256)),
        activation=pick("relu", "silu"),
        dropout=pick(0.0, 0.15, 0.3, 0.5),
        weight_decay=pick(0.0001, 0.01, 0.1),
        learning_rate=pick(0.002, 0.004, 0.008),
        passes=pick(8, 16, 32),
        batch=pick(256, 512, 1024),
        other_sizes=pick(0.0, 0.25, 0.5),
    )
    return Candidate(f"r3-network-{number:02}", model, pick("market", "all"), "level")


CANDIDATES = [network(number) for number in range(32)]
