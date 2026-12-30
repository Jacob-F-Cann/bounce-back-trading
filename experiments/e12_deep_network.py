"""Experiment 12: a deep network that reads each stock's last 63 days beside the current inputs."""

import numpy as np
import pandas as pd
import torch
from torch import nn

from stockrec.features import wide_close
from stockrec.night import History, Version

NUMBER = 12
DAYS = 63
WEEK = 7  # days in each step that the attention network reads
LIMIT = 10.0  # moves beyond this many usual moves are cut to it
SEEDS = range(3)
PASSES = 5
BATCH = 512
PATH = tuple(f"{kind}_{lag}" for kind in ("move", "day_range") for lag in reversed(range(DAYS)))


def paths(history: History) -> pd.DataFrame:
    """Each stock's daily moves and ranges, oldest first, in units of its own usual daily move."""
    index = history.features.index
    close = wide_close(history.prices, history.calendar)
    high_low = (history.prices["high"] - history.prices["low"]) / history.prices["close"]
    ranges = high_low.unstack("ticker").reindex(index=close.index, columns=close.columns)
    moves = close.pct_change(fill_method=None)
    usual = moves.rolling(DAYS).std()
    at = close.index.get_indexer(index.get_level_values("date"))
    stock = close.columns.get_indexer(index.get_level_values("ticker"))
    out = {}
    for kind, table in (("move", moves), ("day_range", ranges)):
        for lag in range(DAYS):
            scaled = table.shift(lag) / usual
            values = scaled.clip(-LIMIT, LIMIT).fillna(0.0).to_numpy("float32")
            out[f"{kind}_{lag}"] = values[at, stock]
    return pd.DataFrame(out, index=index)[list(PATH)]


class PathNetwork(nn.Module):
    """A reader turns the path into 32 numbers; two layers combine them with the ranked inputs."""

    def __init__(self, kind: str, n_inputs: int):
        super().__init__()
        self.kind = kind
        if kind == "convolution":
            self.reader = nn.Sequential(
                nn.Conv1d(2, 16, 5, stride=2),
                nn.ReLU(),
                nn.Conv1d(16, 32, 5, stride=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
            )
        elif kind == "recurrent":
            self.reader = nn.GRU(2, 32, batch_first=True)
        else:
            self.enter = nn.Conv1d(2, 32, WEEK, stride=WEEK)
            self.position = nn.Parameter(torch.zeros(DAYS // WEEK, 32))
            self.reader = nn.TransformerEncoderLayer(32, 4, 64, dropout=0.1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(32 + n_inputs, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)
        )

    def forward(self, path, inputs):  # path: rows x 2 x DAYS
        if self.kind == "convolution":
            read = self.reader(path)
        elif self.kind == "recurrent":
            read = self.reader(path.transpose(1, 2))[0][:, -1]
        else:
            read = self.reader(self.enter(path).transpose(1, 2) + self.position).mean(dim=1)
        return self.head(torch.cat([read, inputs], dim=1)).squeeze(1)


def split(X: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
    path = torch.tensor(X[list(PATH)].to_numpy("float32")).reshape(-1, 2, DAYS)
    inputs = torch.tensor(X.drop(columns=list(PATH)).to_numpy("float32"))
    return path, inputs


def fit_one(kind: str, seed: int, X_train, y_train, X_test) -> np.ndarray:
    torch.manual_seed(seed)
    path, inputs = split(X_train)
    target = torch.tensor(y_train.to_numpy("float32"))
    model = PathNetwork(kind, inputs.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(PASSES):
        for rows in torch.randperm(len(target)).split(BATCH):
            optimiser.zero_grad()
            loss(model(path[rows], inputs[rows]), target[rows]).backward()
            optimiser.step()
    model.eval()
    with torch.inference_mode():
        return model(*split(X_test)).sigmoid().numpy().astype("float64")


def network(kind: str) -> Version:
    def fit_predict(X_train, y_train, X_test):
        fits = [fit_one(kind, seed, X_train, y_train, X_test) for seed in SEEDS]
        return np.mean(fits, axis=0)

    return Version(fit_predict, raw=PATH, new_inputs=paths, n_fits=len(SEEDS))


VERSIONS = {kind: network(kind) for kind in ("convolution", "recurrent", "attention")}
