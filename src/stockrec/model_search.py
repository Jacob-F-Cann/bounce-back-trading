"""Scores many models on 2006 to 2017 and keeps a leaderboard, for docs/MODEL_SEARCH.md."""

import runpy
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone, is_classifier

from stockrec import night, quant_inputs
from stockrec.config import FEATURES, JUMP_FEATURES, Config
from stockrec.evaluate import auc_by_date, flag_top
from stockrec.extra_inputs import RANKED, RAW, extra_inputs
from stockrec.features import make_jump_labels
from stockrec.model import rank_features, test_blocks

LAST_DAY = "2017-12-31"  # later prices are cut off before anything is calculated
SPLIT = "2013-01-01"  # the leaderboard shows the years before and after this day separately
RESULTS = Path("docs/search_results.csv")
SCORES = Path("data/search")  # each model's scores, for averaging models later
MOVE_SIZES = (0.02, 0.03, 0.05, 0.08, 0.12)
MARKET = ["vol_21", "vol_63", "vol_252", "ret_21", "drawdown_252"]
OTHERS = [name for name in [*FEATURES, "dollar_vol_21"] if name not in JUMP_FEATURES]
COLUMNS = ["name", "retrain", "inputs", "target", "auc", "auc_early", "auc_late", "top_fifth"]


@dataclass(frozen=True)
class Candidate:
    """One model to try: an unfitted scikit-learn estimator, its inputs and its target."""

    name: str
    model: Any
    inputs: str = "current"  # see input_columns
    target: str = "jump"  # or "level"


class SearchData(NamedTuple):
    inputs: pd.DataFrame  # every input, for the rows the current model can use
    targets: pd.DataFrame  # jump and level
    positions: np.ndarray  # each row's place in the calendar
    calendar: pd.DatetimeIndex
    tested: np.ndarray  # rows on the weekly test dates


def market_inputs(features: pd.DataFrame) -> pd.DataFrame:
    """The middle stock's value of each MARKET input per date, and the share of stocks due."""
    days = features.groupby(level="date")
    market = days[MARKET].median().add_prefix("market_")
    market["market_spread"] = days["vol_63"].quantile(0.9) - days["vol_63"].quantile(0.1)
    market["market_big_moves"] = days["max5"].mean()
    market["market_due"] = days["due5"].mean()
    return market


def search_inputs(history: night.History, benchmark: str, vix: pd.Series) -> pd.DataFrame:
    """Every input of the search, for the rows with all current inputs.

    A stock without one of the other inputs gets the middle value of its date, so that no row
    is lost.
    """
    current = rank_features(history.features, JUMP_FEATURES)
    rows = history.features.loc[current.index]
    others = rows[OTHERS].groupby(level="date").rank(pct=True) - 0.5
    market = market_inputs(rows).reindex(current.index.get_level_values("date"))
    market.index = current.index
    table = pd.concat([current, others.fillna(0.0), market], axis=1).dropna()

    extra = extra_inputs(history, benchmark).loc[current.index]
    extra = extra.join(quant_inputs.quant_inputs(history, benchmark, vix))
    ranked = [name for group in (RANKED | quant_inputs.RANKED).values() for name in group]
    ranks = extra[ranked].groupby(level="date").rank(pct=True) - 0.5
    raw = extra.drop(columns=ranked)
    raw = raw.fillna(raw.groupby(level="date").transform("median"))
    extra = pd.concat([ranks, raw], axis=1).fillna(0.0)
    return table.join(extra).astype("float32")


def input_columns(inputs: str, names: pd.Index) -> list[str]:
    """The columns behind a candidate's `inputs`.

    `current`, `market` and `all` each hold the one before. After them come any groups of
    extra_inputs or quant_inputs, as in "all+gaps+vix", or "all+everything" for all of
    extra_inputs.
    """
    base, *groups = inputs.split("+")
    market = [name for name in names if name.startswith("market_")]
    bases = {
        "current": JUMP_FEATURES,
        "market": [*JUMP_FEATURES, *market],
        "all": [*JUMP_FEATURES, *OTHERS, *market],
    }
    extra = RANKED | RAW
    if groups == ["everything"]:
        groups = list(extra)
    extra |= quant_inputs.RANKED | quant_inputs.RAW
    return [*bases[base], *(name for group in groups for name in extra[group])]


def prepare(
    prices: pd.DataFrame, earnings: pd.DataFrame, vix: pd.Series, cfg: Config
) -> SearchData:
    """Inputs, targets and test dates up to LAST_DAY. ValueError if an input looks ahead."""
    history = night.make_history(prices, earnings, LAST_DAY, cfg)
    make_inputs = partial(search_inputs, benchmark=cfg.benchmark, vix=vix)
    night.check_no_lookahead(night.Version(None, new_inputs=make_inputs), history, cfg)
    inputs = make_inputs(history).sort_index()
    moves = [
        make_jump_labels(history.prices, cfg.benchmark, cfg.jump_horizon, size)["jump"]
        for size in MOVE_SIZES
    ]
    level = pd.concat(moves, axis=1).sum(axis=1, skipna=False)
    targets = pd.DataFrame({"jump": moves[MOVE_SIZES.index(cfg.jump_size)], "level": level})
    targets = targets.reindex(inputs.index).dropna()
    inputs = inputs.loc[targets.index]
    positions = history.calendar.get_indexer(inputs.index.get_level_values("date"))
    first = positions.min() + cfg.min_train
    tested = (positions >= first) & ((positions - first) % cfg.jump_horizon == 0)
    return SearchData(inputs, targets, positions, history.calendar, tested)


def walk_forward(candidate: Candidate, data: SearchData, retrain: int, cfg: Config) -> pd.Series:
    """The candidate's score for every tested row, refitted every `retrain` trading days."""
    columns = input_columns(candidate.inputs, data.inputs.columns)
    X, y = data.inputs[columns], data.targets[candidate.target]
    first = data.positions[data.tested].min()
    learnable = data.positions % cfg.train_step == 0
    parts = []
    blocks = test_blocks(data.calendar, first, cfg.jump_horizon, replace(cfg, test_size=retrain))
    for start, end, last_train in blocks:
        test = data.tested & (data.positions >= start) & (data.positions < end)
        if not test.any():
            continue
        train = learnable & (data.positions <= last_train)
        model = clone(candidate.model).fit(X[train], y[train])
        if is_classifier(model):
            scores = model.predict_proba(X[test])[:, 1]
        else:
            scores = model.predict(X[test])
        parts.append(pd.Series(scores, index=X.index[test], dtype="float64"))
    return pd.concat(parts)


def summarise(scores: pd.Series, data: SearchData, cfg: Config) -> dict[str, float]:
    """The leaderboard's numbers for one set of scores."""
    table = pd.DataFrame({"score": scores, "jump": data.targets["jump"].loc[scores.index]})
    daily = auc_by_date(table, "jump", ["score"])["auc_score"]
    return {
        "auc": daily.mean(),
        "auc_early": daily[daily.index < SPLIT].mean(),
        "auc_late": daily[daily.index >= SPLIT].mean(),
        "top_fifth": 100 * table["jump"][flag_top(table["score"], cfg)].mean(),
    }


def average_ranks(scores: list[pd.Series]) -> pd.Series:
    """The mean of several models' ranks of the stocks, date by date."""
    ranks = [each.groupby(level="date").rank(pct=True) for each in scores]
    return pd.concat(ranks, axis=1).mean(axis=1)


def load_candidates(path: Path) -> list[Candidate]:
    """CANDIDATES from a search file. ValueError if two share a name."""
    candidates = runpy.run_path(str(path))["CANDIDATES"]
    names = [candidate.name for candidate in candidates]
    if len(set(names)) < len(names):
        raise ValueError(f"{path}: two candidates share a name")
    return candidates


def read_results(path: Path = RESULTS) -> pd.DataFrame:
    """Every try so far, best first; empty if there are none."""
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path).sort_values("auc", ascending=False, ignore_index=True)


def _scores_file(folder: Path, name: str, retrain: int) -> Path:
    return folder / f"{name}-{retrain}.parquet"


def save_result(row: dict, scores: pd.Series, results: Path, folder: Path) -> None:
    """Add one try to the results, and keep its scores."""
    folder.mkdir(parents=True, exist_ok=True)
    file = _scores_file(folder, row["name"], row["retrain"])
    scores.rename("score").to_frame().to_parquet(file)
    line = pd.DataFrame([row], columns=COLUMNS)
    line.to_csv(results, mode="a", header=not results.exists(), index=False, float_format="%.6g")


def _try(candidate: Candidate, data: SearchData, retrain: int, cfg: Config) -> tuple:
    scores = walk_forward(candidate, data, retrain, cfg)
    about = [candidate.name, retrain, candidate.inputs, candidate.target]
    row = dict(zip(COLUMNS, about, strict=False)) | summarise(scores, data, cfg)
    return row, scores


def run(
    candidates: list[Candidate],
    data: SearchData,
    retrain: int,
    cfg: Config,
    jobs: int = 1,
    results: Path = RESULTS,
    folder: Path = SCORES,
) -> Iterator[dict]:
    """Score every candidate not yet tried with this `retrain`. Each is saved as it finishes."""
    past = read_results(results)
    done = set(past.loc[past["retrain"] == retrain, "name"])
    waiting = [candidate for candidate in candidates if candidate.name not in done]
    tries = Parallel(n_jobs=jobs, return_as="generator_unordered")(
        delayed(_try)(candidate, data, retrain, cfg) for candidate in waiting
    )
    for row, scores in tries:
        save_result(row, scores, results, folder)
        yield row


def blend(
    name: str,
    members: list[str],
    data: SearchData,
    retrain: int,
    cfg: Config,
    results: Path = RESULTS,
    folder: Path = SCORES,
) -> dict:
    """Score and save the average rank of models already tried with this `retrain`."""
    past = read_results(results)
    if ((past["name"] == name) & (past["retrain"] == retrain)).any():
        raise ValueError(f"{name} has been tried")
    files = [_scores_file(folder, member, retrain) for member in members]
    scores = average_ranks([pd.read_parquet(file)["score"] for file in files])
    about = {"name": name, "retrain": retrain, "inputs": "+".join(members), "target": "blend"}
    row = about | summarise(scores, data, cfg)
    save_result(row, scores, results, folder)
    return row
