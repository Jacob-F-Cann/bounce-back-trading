"""Compares models of price ranges on 2006 to 2017, for docs/PRICE_RANGES.md."""

import warnings
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stockrec.config import Config
from stockrec.evaluate import tstat
from stockrec.features import get_calendar, make_range_labels
from stockrec.model import test_blocks
from stockrec.ranges import (
    HORIZONS,
    QUANTILES,
    RANGES,
    RangeModel,
    learn_multiples,
    make_ranges,
    range_inputs,
)

FIRST_DAY, LAST_DAY = "2006-01-01", "2017-12-31"  # later prices are cut off before anything else
SPLIT = "2013-01-01"
EVERY = 5  # one date a week, to train and to test
MIN_DOLLARS = 1e6  # median daily trading a stock needs to be learned from or scored
BELL_CURVE = np.array([-1.95996, -1.28155, -0.67449, 0.0, 0.67449, 1.28155, 1.95996])
CLOSE_ENOUGH = 1.005  # a simpler model this near the best loss is chosen
LIMITS = {80: (0.78, 0.82), 95: (0.935, 0.965)}
GROUP_LIMITS = (0.75, 0.85)
MIN_TSTAT = 3.0
RESULTS = Path("docs/range_results.csv")
COMPANIES = Path("training_universe.csv")  # ticker and group: member or former
VIX = "^VIX"


def read_companies(path: Path = COMPANIES) -> pd.Series:
    """The group of each company beyond the app's stocks, by ticker."""
    return pd.read_csv(path, index_col="ticker", keep_default_na=False)["group"]


def read_results(path: Path = RESULTS) -> pd.DataFrame:
    """The saved comparison, by horizon, group and model."""
    return pd.read_csv(path, index_col=["horizon", "group", "model"]).sort_index()


def _on_one_scale(model):
    return make_pipeline(StandardScaler(), model)


LEARNED: dict[str, Callable] = {
    "linear": lambda: _on_one_scale(Ridge(alpha=10.0)),
    "boosted": lambda: HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=200, max_leaf_nodes=12, min_samples_leaf=300, random_state=0
    ),
    "network": lambda: _on_one_scale(
        MLPRegressor(
            hidden_layer_sizes=(32, 16), alpha=1.0, batch_size=1024, max_iter=8, random_state=0
        )
    ),
}
# In order of simplicity. Two of a kind are ordered by how many stocks trained them.
ORDER = ["rule", "shape"]
ORDER += [f"{name}-{stocks}" for name in [*LEARNED, "average"] for stocks in ("own", "wide")]


class RangeData(NamedTuple):
    inputs: pd.DataFrame
    labels: pd.DataFrame
    positions: np.ndarray  # each row's place in the calendar
    calendar: pd.DatetimeIndex
    own: np.ndarray  # rows of the app's stocks
    horizon: int


def _traded(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    dollars = (prices["close"] * prices["volume"]).unstack("ticker").reindex(calendar)
    return dollars.rolling(63, min_periods=42).median().iloc[::EVERY].stack()


def prepare(
    prices: pd.DataFrame,
    vix: pd.Series,
    earnings: pd.DataFrame,
    own: list[str],
    horizon: int,
    cfg: Config,
) -> RangeData:
    """Inputs and outcomes up to LAST_DAY. The cut comes before any calculation."""
    prices = prices[prices.index.get_level_values("date") <= LAST_DAY]
    earnings = earnings[earnings["date"] <= LAST_DAY]
    calendar = get_calendar(prices, cfg.benchmark)
    inputs = range_inputs(prices, vix[:LAST_DAY], earnings, cfg.benchmark, horizon, EVERY)
    traded = _traded(prices, calendar).reindex(inputs.index)
    inputs = inputs[traded >= MIN_DOLLARS]
    labels = make_range_labels(prices, cfg.benchmark, horizon).reindex(inputs.index).dropna()
    inputs = inputs.loc[labels.index]
    positions = calendar.get_indexer(inputs.index.get_level_values("date"))
    is_own = inputs.index.get_level_values("ticker").isin(own)
    return RangeData(inputs, labels.astype("float64"), positions, calendar, is_own, horizon)


def _predict_block(data: RangeData, start: int, end: int, last_train: int) -> pd.DataFrame:
    """Every model's ranges for one test block, with the model as the outer column level."""
    test = (data.positions >= start) & (data.positions < end)
    past = data.positions <= last_train
    asked = data.inputs[test]
    vol = np.exp(asked["vol_63"].astype("float64"))
    # The network stops after a few passes on purpose.
    warnings.simplefilter("ignore", ConvergenceWarning)
    out = {"rule": make_ranges(vol, BELL_CURVE, data.horizon)}
    past_vol = np.exp(data.inputs["vol_63"][past & data.own].astype("float64"))
    multiples = learn_multiples(data.labels["move"][past & data.own], past_vol, data.horizon)
    out["shape"] = make_ranges(vol, multiples, data.horizon)
    for stocks, rows in {"own": past & data.own, "wide": past}.items():
        inputs, labels = data.inputs[rows], data.labels[rows]
        models = {
            name: RangeModel(make(), data.horizon).fit(inputs, labels)
            for name, make in LEARNED.items()
        }
        ranges = {f"{name}-{stocks}": model.predict(asked) for name, model in models.items()}
        out |= ranges
        out[f"average-{stocks}"] = sum(ranges.values()) / len(ranges)
    return pd.concat(out, axis=1)


def walk_forward(data: RangeData, cfg: Config, jobs: int = 1) -> pd.DataFrame:
    """Every model's ranges for every row from FIRST_DAY on, refitted once a year."""
    first = int(data.calendar.searchsorted(pd.Timestamp(FIRST_DAY)))
    yearly = replace(cfg, test_size=252)
    blocks = test_blocks(data.calendar, first, data.horizon, yearly)
    parts = Parallel(n_jobs=jobs)(delayed(_predict_block)(data, *block) for block in blocks)
    return pd.concat(parts)


def quantile_loss(moves: pd.Series, ranges: pd.DataFrame) -> pd.Series:
    """Mean quantile loss of each row, in percentage points of return."""
    miss = -ranges.sub(moves, axis=0)
    levels = np.array(QUANTILES)
    return 100 * np.maximum(levels * miss, (levels - 1) * miss).mean(axis=1)


def held(moves: pd.Series, ranges: pd.DataFrame, percent: int) -> pd.Series:
    """Whether each outcome landed inside the range."""
    low, high = RANGES[percent]
    return (moves >= ranges[low]) & (moves <= ranges[high])


def summarise(data: RangeData, ranges: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    """One line per model, over the rows of `ranges` that `rows` marks."""
    ranges = ranges[rows]
    moves = data.labels["move"].loc[ranges.index]
    dates = ranges.index.get_level_values("date")
    vol = data.inputs["vol_63"].loc[ranges.index]
    third = np.ceil(vol.groupby(level="date").rank(pct=True) * 3)
    apart = -(-data.horizon // EVERY)  # weeks until outcomes no longer overlap
    loss = {name: quantile_loss(moves, ranges[name]) for name in ORDER}
    weekly = pd.DataFrame(loss).groupby(level="date").mean()
    lines = {}
    for name in ORDER:
        inside = held(moves, ranges[name], 80)
        gain = weekly["rule"] - weekly[name]
        by_third = inside.groupby(third).mean()
        by_year = inside.groupby(dates.year).mean()
        lines[name] = {
            "loss": weekly[name].mean(),
            "loss_early": weekly[name][:SPLIT].mean(),
            "loss_late": weekly[name][SPLIT:].mean(),
            "gain_tstat": tstat(gain.iloc[::apart]),
            "held_80": inside.mean(),
            "held_95": held(moves, ranges[name], 95).mean(),
            "calm": by_third[1.0],
            "middle": by_third[2.0],
            "volatile": by_third[3.0],
            "worst_year": by_year.min(),
            "width_80": 100 * (ranges[name][0.90] - ranges[name][0.10]).mean(),
        }
    return pd.DataFrame(lines).T.rename_axis("model")


def choose(summaries: dict[int, pd.DataFrame]) -> str:
    """The simplest model whose loss, averaged over the horizons, is near the best."""
    relative = [table["loss"] / table["loss"].min() for table in summaries.values()]
    mean = sum(relative) / len(relative)
    return next(name for name in ORDER if mean[name] <= mean.min() * CLOSE_ENOUGH)


def marks(summary: pd.DataFrame, name: str) -> dict[str, bool]:
    """The marks of docs/PRICE_RANGES.md for one model and horizon."""
    row, rule = summary.loc[name], summary.loc["rule"]
    low, high = GROUP_LIMITS
    return {
        "lower loss in both halves": bool(
            row["loss_early"] < rule["loss_early"] and row["loss_late"] < rule["loss_late"]
        ),
        "clear gain": bool(row["gain_tstat"] >= MIN_TSTAT),
        "80% range holds": LIMITS[80][0] <= row["held_80"] <= LIMITS[80][1],
        "95% range holds": LIMITS[95][0] <= row["held_95"] <= LIMITS[95][1],
        "holds for calm and volatile stocks": bool(
            row[["calm", "middle", "volatile"]].between(low, high).all()
        ),
    }


def compare(
    prices: pd.DataFrame,
    earnings: pd.DataFrame,
    own: list[str],
    groups: pd.Series,
    cfg: Config,
    jobs: int = 1,
) -> pd.DataFrame:
    """Every model's summary by horizon and group of stocks: own, member and former."""
    vix = prices["close"].xs(VIX, level="ticker")
    prices = prices.drop(index=VIX, level="ticker")
    tables = {}
    for horizon in HORIZONS:
        data = prepare(prices, vix, earnings, own, horizon, cfg)
        ranges = walk_forward(data, cfg, jobs)
        group = ranges.index.get_level_values("ticker").map(groups).fillna("own")
        for name in ("own", *sorted(groups.unique(), reverse=True)):
            tables[horizon, name] = summarise(data, ranges, np.asarray(group == name))
    return pd.concat(tables, names=["horizon", "group"])
