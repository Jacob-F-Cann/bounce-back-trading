"""Experiment 15: frozen FinBERT on the last earnings release, with small trained final layers."""

from functools import cache

import numpy as np
import pandas as pd
import torch
from torch import nn

from stockrec.night import History, Version
from stockrec.releases import read_vectors

NUMBER = 15
FOLDER = "data/releases/before_2018-01-01"
YEAR = 252  # trading days
SEEDS = range(3)
PASSES = 5
BATCH = 512


@cache
def vectors() -> tuple[pd.DataFrame, np.ndarray]:
    return read_vectors(FOLDER)


def last_release(releases: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Row number in `releases` of each stock's last release; -1 before the first.

    A release counts from the first trading day after its filing date.
    """
    known = calendar.searchsorted(releases["date"], side="right")
    inside = known < len(calendar)
    rows = releases[inside].assign(known=calendar[known[inside]], row=releases.index[inside])
    rows = rows.sort_values(["ticker", "date"], kind="stable")
    last = rows.groupby(["known", "ticker"])["row"].last().unstack("ticker")
    return last.reindex(calendar).ffill().fillna(-1)


def release_rows(history: History) -> pd.DataFrame:
    """Which release each stock-date may read: the last one, and the last one a year ago."""
    index = history.features.index
    table = last_release(vectors()[0], history.calendar)
    table = table.reindex(columns=index.unique("ticker"), fill_value=-1)
    at = table.index.get_indexer(index.get_level_values("date"))
    stock = table.columns.get_indexer(index.get_level_values("ticker"))
    older = table.shift(YEAR, fill_value=-1)
    out = {"release": table.to_numpy()[at, stock], "year_old": older.to_numpy()[at, stock]}
    return pd.DataFrame(out, index=index)


class FinalLayers(nn.Module):
    def __init__(self, n_numbers: int, n_inputs: int):
        super().__init__()
        self.words = nn.Sequential(nn.Linear(n_numbers, 32), nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Sequential(
            nn.Linear(32 + n_inputs, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1)
        )

    def forward(self, numbers, inputs):
        return self.head(torch.cat([self.words(numbers), inputs], dim=1)).squeeze(1)


def tensors(X: pd.DataFrame, column: str, use_inputs: bool, scale) -> tuple:
    """FinBERT's scaled numbers for each row's release, and the other inputs with a marker."""
    rows = X[column].to_numpy("int64")
    has_release = rows >= 0
    centre, spread = scale
    numbers = (vectors()[1][rows] - centre) / spread
    numbers[~has_release] = 0.0
    inputs = X.drop(columns=column) if use_inputs else X[[]]
    inputs = np.column_stack([inputs.to_numpy("float32"), has_release.astype("float32")])
    return torch.tensor(numbers), torch.tensor(inputs)


def training_scale(X_train: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of the numbers of the releases seen in training."""
    seen = X_train[column].unique().astype("int64")
    seen = seen[seen >= 0]
    if not len(seen):
        return np.float32(0), np.float32(1)
    numbers = vectors()[1][seen]
    return numbers.mean(axis=0), numbers.std(axis=0) + np.float32(1e-6)


def fit_one(seed: int, train: tuple, target: torch.Tensor, test: tuple) -> np.ndarray:
    torch.manual_seed(seed)
    model = FinalLayers(train[0].shape[1], train[1].shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(PASSES):
        for rows in torch.randperm(len(target)).split(BATCH):
            optimiser.zero_grad()
            loss(model(train[0][rows], train[1][rows]), target[rows]).backward()
            optimiser.step()
    model.eval()
    with torch.inference_mode():
        return model(*test).sigmoid().numpy().astype("float64")


def reader(column: str, use_inputs: bool = True) -> Version:
    def fit_predict(X_train, y_train, X_test):
        scale = training_scale(X_train, column)
        train, test = (tensors(X, column, use_inputs, scale) for X in (X_train, X_test))
        target = torch.tensor(y_train.to_numpy("float32"))
        return np.mean([fit_one(seed, train, target, test) for seed in SEEDS], axis=0)

    return Version(fit_predict, raw=(column,), new_inputs=release_rows, n_fits=len(SEEDS))


VERSIONS = {
    "release": reader("release"),
    "words_only": reader("release", use_inputs=False),
    "year_old": reader("year_old"),  # the control, never chosen: see docs/RELEASE_TEST.md
}
