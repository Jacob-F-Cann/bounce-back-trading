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

    def _steps_per_pass(self, n_rows: int) -> int:
        return -(-n_rows // self.batch)

    def _batches(self, X: torch.Tensor) -> list[torch.Tensor]:
        """The rows of each step of one pass, in a new random order."""
        return torch.randperm(len(X)).split(self.batch)

    def _loss(self, outputs, passed, rows, weights) -> torch.Tensor:
        return nn.functional.binary_cross_entropy_with_logits(outputs, passed, weight=weights)

    def _train(self, X: torch.Tensor, passed: torch.Tensor, seed: int) -> nn.Sequential:
        torch.manual_seed(seed)
        network = self._build(X.shape[1])
        weights = torch.full((self.n_sizes,), float(self.other_sizes))
        weights[self.step - 1] = 1.0
        optimiser = torch.optim.AdamW(
            network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        n_steps = self.passes * self._steps_per_pass(len(X))
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, n_steps)
        network.train()
        for _ in range(self.passes):
            for rows in self._batches(X):
                optimiser.zero_grad()
                self._loss(network(X[rows]), passed[rows], rows, weights).backward()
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

    def _outputs(self, X) -> torch.Tensor:
        """Each network's output for `step`, one row per network."""
        scaled = self._scale(X)
        with torch.inference_mode():
            return torch.stack([network(scaled)[:, self.step - 1] for network in self.networks_])

    def predict(self, X) -> np.ndarray:
        return self._outputs(X).sigmoid().mean(dim=0).double().numpy()


class OrderNetwork(SizeNetwork):
    """Learns which stocks of a date move more than the others, not how likely a move is.

    It compares every two stocks of a date, and each date counts equally. A step takes whole
    dates, about `batch` rows together. `fit` needs rows with a `date` index level. The result
    only ranks the stocks of one date: it is not a chance, and dates cannot be compared.
    """

    def fit(self, X, y):
        self.dates_ = torch.from_numpy(X.index.get_level_values("date").factorize()[0])
        return super().fit(X, y)

    def _dates_per_step(self) -> int:
        n_dates = int(self.dates_.max()) + 1
        return max(1, round(self.batch * n_dates / len(self.dates_)))

    def _steps_per_pass(self, n_rows: int) -> int:
        return -(-(int(self.dates_.max()) + 1) // self._dates_per_step())

    def _batches(self, X: torch.Tensor) -> list[torch.Tensor]:
        by_date = self.dates_.argsort(stable=True).split(self.dates_.bincount().tolist())
        order = torch.randperm(len(by_date)).split(self._dates_per_step())
        return [torch.cat([by_date[date] for date in dates]) for dates in order]

    def _loss(self, outputs, passed, rows, weights) -> torch.Tensor:
        sizes = self.dates_[rows].unique_consecutive(return_counts=True)[1].tolist()
        losses = []
        for scores, moved in zip(outputs.split(sizes), passed.split(sizes), strict=True):
            pairs = moved[:, None] * (1 - moved[None])  # 1 if only the first of two passed
            wrong = nn.functional.softplus(scores[None] - scores[:, None])
            mean = (wrong * pairs).sum(dim=(0, 1)) / pairs.sum(dim=(0, 1)).clamp(min=1)
            losses.append((mean * weights).mean())
        return torch.stack(losses).mean()

    def predict(self, X) -> np.ndarray:
        return self._outputs(X).mean(dim=0).double().numpy()
