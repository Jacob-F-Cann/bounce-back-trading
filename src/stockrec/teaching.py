"""One invented problem that every modelling approach learns, to show how each one thinks.

Will a stock have a 5% day next week, given how much it usually moves and how soon it reports?
The true chance is known here, because the data is made up from it.
"""

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

INPUTS = ["days", "moves"]
DAYS = np.arange(0, 31)  # days until the next earnings report
MOVES = np.arange(0, 101, 5)  # how much the stock usually moves, as a percentile
REPORT_WINDOW = 5  # a report within this many days raises the true chance
N_ROWS = 2500
TREES_SHOWN = 8

LINEAR, BOOSTED, FOREST = "Linear", "Boosted trees", "Random forest"
NETWORK, BLEND, TRUTH = "Neural network", "Blend", "Truth"


class Lesson(NamedTuple):
    """What each approach learned.

    A map holds a chance for each of MOVES (rows) and DAYS (columns). `stages` has the maps of
    each approach by how far it had got: trees built, or passes over the data. An approach that
    is fitted in one go has the single stage 1.
    """

    truth: pd.DataFrame
    stages: dict[str, dict[int, pd.DataFrame]]
    single_trees: list[pd.DataFrame]  # maps of some of the forest's trees
    small_tree: pd.DataFrame  # one short tree, a row per node

    def final(self, approach: str) -> pd.DataFrame:
        return list(self.stages[approach].values())[-1]


def true_chance(days: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Rises with the usual move, and jumps when a report is close."""
    size = moves / 100
    return 0.04 + 0.30 * size**2 + (days <= REPORT_WINDOW) * (0.15 + 0.35 * size)


def make_sample(seed: int = 0) -> pd.DataFrame:
    """Invented stocks with both inputs and whether a 5% day followed."""
    draw = np.random.default_rng(seed)
    days = draw.integers(DAYS[0], DAYS[-1] + 1, N_ROWS)
    moves = draw.uniform(0, 100, N_ROWS)
    happened = draw.random(N_ROWS) < true_chance(days, moves)
    return pd.DataFrame({"days": days, "moves": moves, "jump": happened.astype(int)})


def _grid() -> pd.DataFrame:
    moves, days = np.meshgrid(MOVES, DAYS, indexing="ij")
    return pd.DataFrame({"days": days.ravel(), "moves": moves.ravel()})


def _map(chances: np.ndarray) -> pd.DataFrame:
    table = np.asarray(chances).reshape(len(MOVES), len(DAYS))
    return pd.DataFrame(
        table, index=pd.Index(MOVES, name="moves"), columns=pd.Index(DAYS, name="days")
    )


def _boosted_stages(X, y, grid, stages=(1, 5, 20, 60, 150)) -> dict[int, pd.DataFrame]:
    model = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.05,
        max_iter=stages[-1],
        min_samples_leaf=40,
        early_stopping=False,
        random_state=0,
    ).fit(X, y)
    steps = enumerate(model.staged_predict_proba(grid), start=1)
    return {count: _map(chances[:, 1]) for count, chances in steps if count in stages}


def _forest_stages(X, y, grid, stages=(1, 3, 10, 30, 200)) -> tuple[dict, list]:
    """The average of the first trees for each stage, and some single trees."""
    model = RandomForestClassifier(stages[-1], min_samples_leaf=15, random_state=0).fit(X, y)
    trees = [tree.predict_proba(grid.to_numpy())[:, 1] for tree in model.estimators_]
    averages = {count: _map(np.mean(trees[:count], axis=0)) for count in stages}
    return averages, [_map(tree) for tree in trees[:TREES_SHOWN]]


def _network_stages(X, y, grid, stages=(1, 5, 20, 60, 200)) -> dict[int, pd.DataFrame]:
    scale = StandardScaler().fit(X)
    model = MLPClassifier((32, 16), learning_rate_init=0.003, batch_size=128, random_state=0)
    maps = {}
    for count in range(1, stages[-1] + 1):
        model.partial_fit(scale.transform(X), y, classes=[0, 1])
        if count in stages:
            maps[count] = _map(model.predict_proba(scale.transform(grid))[:, 1])
    return maps


def _small_tree(X, y) -> pd.DataFrame:
    """A two-question tree. `input` is None at a leaf; `yes` is the branch at or below `limit`."""
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=100, random_state=0).fit(X, y).tree_
    return pd.DataFrame(
        {
            "input": [INPUTS[i] if i >= 0 else None for i in tree.feature],
            "limit": tree.threshold,
            "yes": tree.children_left,
            "no": tree.children_right,
            "chance": tree.value[:, 0, 1],
        }
    )


def make_lesson() -> Lesson:
    """Fit every approach to the same sample."""
    sample, grid = make_sample(), _grid()
    X, y = sample[INPUTS], sample["jump"]
    linear = make_pipeline(StandardScaler(), LogisticRegression()).fit(X, y)
    forest, single_trees = _forest_stages(X, y, grid)
    stages = {
        LINEAR: {1: _map(linear.predict_proba(grid)[:, 1])},
        BOOSTED: _boosted_stages(X, y, grid),
        FOREST: forest,
        NETWORK: _network_stages(X, y, grid),
    }
    members = [list(stages[name].values())[-1] for name in (BOOSTED, FOREST, NETWORK)]
    stages[BLEND] = {1: sum(members) / len(members)}
    truth = _map(true_chance(grid["days"].to_numpy(), grid["moves"].to_numpy()))
    return Lesson(truth, stages, single_trees, _small_tree(X, y))
