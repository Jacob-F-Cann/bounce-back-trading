"""A neural network for tables, with the scikit-learn interface. It needs PyTorch."""

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "silu": nn.SiLU}


class SizeNetwork(RegressorMixin, BaseEstimator):
    """Learns how large the largest move will be, and predicts the chance that it passes `step`.

    The target is `level` in model_search: how many sizes the largest move passed. The network
    has one output per size. `other_sizes` weighs the sizes other than `step` in training; at 0
    it learns `step` alone. Inputs are standardised and kept within the range seen in training,
    so that a crisis cannot push the network where it has learned nothing. The result is the
    average of `n_seeds` networks that differ only in their random start.
    """

    def __init__(
        self,
        layers=(64, 32),
        activation="relu",
        dropout=0.1,
        weight_decay=0.01,
        learning_rate=0.001,
        passes=6,
        batch=512,
        other_sizes=0.5,
        step=3,
        n_sizes=5,
        n_seeds=3,
    ):
        self.layers = layers
        self.activation = activation
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.learning_rate = learning_rate
        self.passes = passes
        self.batch = batch
        self.other_sizes = other_sizes
        self.step = step
        self.n_sizes = n_sizes
        self.n_seeds = n_seeds

    def _scale(self, X) -> torch.Tensor:
        values = np.clip(np.asarray(X, dtype="float32"), self.low_, self.high_)
        return torch.from_numpy((values - self.mean_) / self.spread_)

    def _build(self, n_inputs: int) -> nn.Sequential:
        parts, width = [], n_inputs
        for size in self.layers:
            parts += [nn.Linear(width, size), ACTIVATIONS[self.activation]()]
            parts.append(nn.Dropout(self.dropout))
            width = size
        return nn.Sequential(*parts, nn.Linear(width, self.n_sizes))

    def _train(self, X: torch.Tensor, passed: torch.Tensor, seed: int) -> nn.Sequential:
        torch.manual_seed(seed)
        network = self._build(X.shape[1])
        weights = torch.full((self.n_sizes,), float(self.other_sizes))
        weights[self.step - 1] = 1.0
        loss = nn.BCEWithLogitsLoss(weight=weights)
        optimiser = torch.optim.AdamW(
            network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        n_steps = self.passes * -(-len(X) // self.batch)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, n_steps)
        network.train()
        for _ in range(self.passes):
            for rows in torch.randperm(len(X)).split(self.batch):
                optimiser.zero_grad()
                loss(network(X[rows]), passed[rows]).backward()
                optimiser.step()
                schedule.step()
        return network.eval()

    def fit(self, X, y):
        torch.set_num_threads(1)  # faster for small networks, and several may train at once
        values = np.asarray(X, dtype="float32")
        self.low_, self.high_ = values.min(axis=0), values.max(axis=0)
        self.mean_ = values.mean(axis=0)
        self.spread_ = values.std(axis=0) + np.float32(1e-6)
        sizes = np.arange(1, self.n_sizes + 1)
        passed = torch.from_numpy((np.asarray(y)[:, None] >= sizes).astype("float32"))
        scaled = self._scale(X)
        self.networks_ = [self._train(scaled, passed, seed) for seed in range(self.n_seeds)]
        return self

    def predict(self, X) -> np.ndarray:
        scaled = self._scale(X)
        with torch.inference_mode():
            chances = [network(scaled)[:, self.step - 1].sigmoid() for network in self.networks_]
        return torch.stack(chances).mean(dim=0).double().numpy()
