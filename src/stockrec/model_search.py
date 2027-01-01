"""Scores many models on 2006 to 2017 and keeps a leaderboard for each question.

The rules are in docs/MODEL_SEARCH.md and docs/VOLATILITY_SEARCH.md.
"""

import runpy
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from functools import partial
from operator import attrgetter
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone, is_classifier

from stockrec import night, quant_inputs
from stockrec.config import FEATURES, JUMP_FEATURES, RISK_FEATURES, Config
from stockrec.evaluate import auc_by_date, flag_top
from stockrec.extra_inputs import RANKED, RAW, extra_inputs
from stockrec.features import make_jump_labels, make_labels, make_range_labels
from stockrec.model import rank_features, test_blocks

LAST_DAY = "2017-12-31"  # later prices are cut off before anything is calculated
SPLIT = "2013-01-01"  # the leaderboard shows the years before and after this day separately
TEST_EVERY = 5  # trading days between test dates
MOVE_SIZES = (0.02, 0.03, 0.05, 0.08, 0.12)
CALM_TO_WILD = (0.2, 0.4, 0.6, 0.8, 0.9)  # shares of the stocks that are calmer
MARKET = ["vol_21", "vol_63", "vol_252", "ret_21", "drawdown_252"]
OTHERS = [name for name in [*FEATURES, "dollar_vol_21"] if name not in JUMP_FEATURES]
COLUMNS = ["name", "retrain", "inputs", "target", "auc", "auc_early", "auc_late", "top_fifth"]


@dataclass(frozen=True)
class Candidate:
    """One model to try: an unfitted scikit-learn estimator, its inputs and its target."""

    name: str
    model: Any
    inputs: str = "current"  # see input_columns
    target: str = "jump"  # one of the question's targets
    train_every: int | None = None  # trading days between training dates; None: cfg.train_step


@dataclass(frozen=True)
class Question:
    """What the models of one search forecast, and where its tries are kept."""

    outcome: str  # the yes or no target that every model is scored on
    horizon: Callable[[Config], int]  # trading days that the outcome covers
    targets: Callable[[pd.DataFrame, Config], pd.DataFrame]  # from prices; holds `outcome`
    results: Path
    scores: Path  # each model's scores, for averaging models later


class SearchData(NamedTuple):
    question: Question
    inputs: pd.DataFrame  # every input, for the rows the current model can use
    targets: pd.DataFrame
    positions: np.ndarray  # each row's place in the calendar
    calendar: pd.DatetimeIndex
    tested: np.ndarray  # rows on the weekly test dates


def jump_targets(prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """`jump`, and `level`: how many of MOVE_SIZES the largest move of the week passed."""
    moves = [
        make_jump_labels(prices, cfg.benchmark, cfg.jump_horizon, size)["jump"]
        for size in MOVE_SIZES
    ]
    level = pd.concat(moves, axis=1).sum(axis=1, skipna=False)
    return pd.DataFrame({"jump": moves[MOVE_SIZES.index(cfg.jump_size)], "level": level})


def volatility_targets(prices: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """`high_vol`, and three that say more about the next month's volatility.

    `size` is its logarithm, `rank` its place among the stocks of the date, and `level` how many
    of CALM_TO_WILD that place passed. Their month starts one day before that of `high_vol`.
    """
    vol = make_range_labels(prices, cfg.benchmark, cfg.horizon)["vol"]
    rank = vol.groupby(level="date").rank(pct=True)
    level = sum((rank > share).astype("float64") for share in CALM_TO_WILD).where(rank.notna())
    return pd.DataFrame(
        {
            "high_vol": make_labels(prices, cfg.benchmark, cfg.horizon)["high_vol"],
            "size": np.log(vol + 0.001),
            "rank": rank,
            "level": level,
        }
    )


QUESTIONS = {
    "jump": Question(
        outcome="jump",
        horizon=attrgetter("jump_horizon"),
        targets=jump_targets,
        results=Path("docs/search_results.csv"),
        scores=Path("data/search"),
    ),
    "volatility": Question(
        outcome="high_vol",
        horizon=attrgetter("horizon"),
        targets=volatility_targets,
        results=Path("docs/volatility_search_results.csv"),
        scores=Path("data/search_volatility"),
    ),
}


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

    `current`, `market` and `all` each hold the one before. `risk` is what the app's volatility
    model uses, and is also in `all`. After them come any groups of
    extra_inputs or quant_inputs, as in "all+gaps+vix", or "all+everything" for all of
    extra_inputs.
    """
    base, *groups = inputs.split("+")
    market = [name for name in names if name.startswith("market_")]
    bases = {
        "risk": RISK_FEATURES,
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
    question: Question, prices: pd.DataFrame, earnings: pd.DataFrame, vix: pd.Series, cfg: Config
) -> SearchData:
    """Inputs, targets and test dates up to LAST_DAY. ValueError if an input looks ahead."""
    history = night.make_history(prices, earnings, LAST_DAY, cfg)
    make_inputs = partial(search_inputs, benchmark=cfg.benchmark, vix=vix)
    night.check_no_lookahead(night.Version(None, new_inputs=make_inputs), history, cfg)
    inputs = make_inputs(history).sort_index()
    targets = question.targets(history.prices, cfg).reindex(inputs.index).dropna()
    inputs = inputs.loc[targets.index]
    positions = history.calendar.get_indexer(inputs.index.get_level_values("date"))
    first = positions.min() + cfg.min_train
    tested = (positions >= first) & ((positions - first) % TEST_EVERY == 0)
    return SearchData(question, inputs, targets, positions, history.calendar, tested)


def walk_forward(candidate: Candidate, data: SearchData, retrain: int, cfg: Config) -> pd.Series:
    """The candidate's score for every tested row, refitted every `retrain` trading days."""
    columns = input_columns(candidate.inputs, data.inputs.columns)
    X, y = data.inputs[columns], data.targets[candidate.target]
    first = data.positions[data.tested].min()
    learnable = data.positions % (candidate.train_every or cfg.train_step) == 0
    parts = []
    horizon = data.question.horizon(cfg)
    blocks = test_blocks(data.calendar, first, horizon, replace(cfg, test_size=retrain))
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
    outcome = data.question.outcome
    table = pd.DataFrame({"score": scores, outcome: data.targets[outcome].loc[scores.index]})
    daily = auc_by_date(table, outcome, ["score"])["auc_score"]
    return {
        "auc": daily.mean(),
        "auc_early": daily[daily.index < SPLIT].mean(),
        "auc_late": daily[daily.index >= SPLIT].mean(),
        "top_fifth": 100 * table[outcome][flag_top(table["score"], cfg)].mean(),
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


def read_results(path: Path) -> pd.DataFrame:
    """Every try so far, best first; empty if there are none."""
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path).sort_values("auc", ascending=False, ignore_index=True)


def _scores_file(folder: Path, name: str, retrain: int) -> Path:
    return folder / f"{name}-{retrain}.parquet"


def save_result(row: dict, scores: pd.Series, question: Question) -> None:
    """Add one try to the question's results, and keep its scores."""
    question.scores.mkdir(parents=True, exist_ok=True)
    file = _scores_file(question.scores, row["name"], row["retrain"])
    scores.rename("score").to_frame().to_parquet(file)
    line = pd.DataFrame([row], columns=COLUMNS)
    is_new = not question.results.exists()
    line.to_csv(question.results, mode="a", header=is_new, index=False, float_format="%.6g")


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
) -> Iterator[dict]:
    """Score every candidate not yet tried with this `retrain`. Each is saved as it finishes."""
    past = read_results(data.question.results)
    done = set(past.loc[past["retrain"] == retrain, "name"])
    waiting = [candidate for candidate in candidates if candidate.name not in done]
    tries = Parallel(n_jobs=jobs, return_as="generator_unordered")(
        delayed(_try)(candidate, data, retrain, cfg) for candidate in waiting
    )
    for row, scores in tries:
        save_result(row, scores, data.question)
        yield row


def blend(name: str, members: list[str], data: SearchData, retrain: int, cfg: Config) -> dict:
    """Score and save the average rank of models already tried with this `retrain`."""
    past = read_results(data.question.results)
    if ((past["name"] == name) & (past["retrain"] == retrain)).any():
        raise ValueError(f"{name} has been tried")
    files = [_scores_file(data.question.scores, member, retrain) for member in members]
    scores = average_ranks([pd.read_parquet(file)["score"] for file in files])
    about = {"name": name, "retrain": retrain, "inputs": "+".join(members), "target": "blend"}
    row = about | summarise(scores, data, cfg)
    save_result(row, scores, data.question)
    return row
