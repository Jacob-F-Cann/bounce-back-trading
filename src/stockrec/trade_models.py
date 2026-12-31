"""Models that choose which of a strategy's trades to keep, for docs/STRATEGY_PLAN.md."""

import runpy
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone, is_classifier

from stockrec import night, setups
from stockrec.config import FEATURES, Config
from stockrec.extra_inputs import RANKED, RAW, extra_inputs
from stockrec.features import compute_features
from stockrec.trade_report import DEAR, SPLIT
from stockrec.trades import add_results

RESULTS = Path("docs/strategy_tries.csv")
KEYS = ["ticker", "signal"]
EXTRA = [name for group in [*RANKED.values(), *RAW.values()] for name in group]
# Simple filters a model has to beat: the calmer half, and the half with the best past year.
FILTERS = {"calm": ("vol_63", -1), "strong": ("mom_12_1", 1)}
MIN_KEPT, MIN_SHARE, MAX_SHARE, MIN_TSTAT = 300, 0.3, 0.7, 2.0


@dataclass(frozen=True)
class Picker:
    """One model to try: an unfitted scikit-learn estimator, its inputs and its target."""

    name: str
    model: Any
    inputs: str = "own"  # or "price", which adds FEATURES, or "all", which adds EXTRA too
    target: str = "result"  # or "beat": whether the trade beat the average stock


class TradeData(NamedTuple):
    strict: pd.DataFrame  # the trades that are scored, with their results and inputs
    broad: pd.DataFrame  # the trades that models learn from
    own: list[str]  # names of the strategy's own inputs
    calendar: pd.DatetimeIndex
    first_year: int


def shared_inputs(history: night.History, benchmark: str) -> pd.DataFrame:
    """FEATURES and EXTRA for every date and stock. All but RAW are ranked within each date."""
    basic = compute_features(history.prices, benchmark)[FEATURES]
    extra = extra_inputs(history, benchmark)
    ranked = [name for group in RANKED.values() for name in group]
    raw = [name for group in RAW.values() for name in group]
    table = pd.concat([basic, extra[ranked]], axis=1)
    table = table.groupby(level="date").rank(pct=True) - 0.5
    return pd.concat([table, extra[raw]], axis=1)[[*FEATURES, *EXTRA]]


def prepare(strategy, prices: pd.DataFrame, earnings: pd.DataFrame, cfg: Config) -> TradeData:
    """A strategy's trades with everything known at their signals. Nothing after LAST_DAY."""
    history = night.make_history(prices, earnings, setups.LAST_DAY, cfg)
    bars = setups.known_bars(prices, cfg)
    shared = shared_inputs(history, cfg.benchmark)
    tables = []
    for rule in (strategy.STRICT, strategy.BROAD):
        found = strategy.find_setups(bars, history.earnings, rule, cfg)
        own = strategy.own_inputs(found, bars, history.earnings)
        trades = setups.find_trades(strategy, bars, history.earnings, rule, cfg)
        trades = add_results(trades, cfg.cost_bps)
        trades["dear"] = add_results(trades, DEAR)["result"]
        trades["beat"] = (trades["result"] > 0).astype(int)
        trades = trades.merge(pd.concat([found[KEYS], own], axis=1), on=KEYS, validate="1:1")
        rows = pd.MultiIndex.from_frame(trades[["signal", "ticker"]])
        inputs = shared.reindex(rows).set_axis(trades.index)
        tables.append(pd.concat([trades, inputs], axis=1))
    return TradeData(*tables, list(own.columns), history.calendar, strategy.FIRST_SCORED)


def input_columns(inputs: str, own: list[str]) -> list[str]:
    """The inputs of a group. ValueError for an unknown one."""
    groups = {"own": own, "price": [*own, *FEATURES], "all": [*own, *FEATURES, *EXTRA]}
    if inputs not in groups:
        raise ValueError(f"unknown inputs {inputs!r}: use {', '.join(groups)}")
    return groups[inputs]


def _years(data: TradeData, cfg: Config) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """For each scored year: the broad trades that had ended before it, and its strict trades."""
    signals = data.strict["signal"].dt.year
    for year in range(data.first_year, signals.max() + 1):
        start = data.calendar.searchsorted(pd.Timestamp(year, 1, 1))
        known = data.broad[data.broad["sold"] < data.calendar[start - cfg.embargo]]
        yield known, data.strict[signals == year]


def _scores(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X)[:, 1] if is_classifier(model) else model.predict(X)


def keep_by_model(picker: Picker, data: TradeData, cfg: Config) -> pd.Series:
    """True for the strict trades scored above the middle score of the trades learned from."""
    columns = input_columns(picker.inputs, data.own)
    parts = []
    for known, trades in _years(data, cfg):
        model = clone(picker.model).fit(known[columns], known[picker.target])
        middle = np.median(_scores(model, known[columns]))
        parts.append(pd.Series(_scores(model, trades[columns]) > middle, trades.index))
    return pd.concat(parts)


def keep_by_filter(column: str, sign: int, data: TradeData, cfg: Config) -> pd.Series:
    """True for the strict trades on the better side of the past trades' middle value."""
    parts = [
        sign * trades[column] > sign * known[column].median() for known, trades in _years(data, cfg)
    ]
    return pd.concat(parts)


def _shares(kept: pd.Series) -> pd.Series:
    """Weights that turn a sum over trades into the mean of the kept ones."""
    return kept / kept.sum()


def difference_tstat(
    results: pd.Series, first: pd.Series, second: pd.Series, dates: pd.Series
) -> float:
    """t-statistic of the mean result of one selection minus another's, counted by month."""
    pull = sum(
        sign * _shares(kept) * (results - results[kept].mean())
        for sign, kept in ((1, first), (-1, second))
    )
    error = np.sqrt((pull.groupby(dates.dt.to_period("M")).sum() ** 2).sum())
    gap = results[first].mean() - results[second].mean()
    return float(gap / error) if error > 1e-12 else np.nan


def summarise(kept: pd.Series, data: TradeData, cfg: Config) -> dict[str, float]:
    """How the kept trades did against all strict trades of the scored years."""
    trades = data.strict.loc[kept.index]
    results, dates = trades["result"], trades["signal"]
    everything = pd.Series(True, kept.index)

    def gain(rows) -> float:
        return results[rows & kept].mean() - results[rows].mean()

    years = dates.dt.year
    out = {
        "trades": len(trades),
        "kept": int(kept.sum()),
        "all_result": results.mean(),
        "kept_result": results[kept].mean(),
        "kept_dear": trades["dear"][kept].mean(),
        "gain": gain(everything),
        "tstat": difference_tstat(results, kept, everything, dates),
        "gain_early": gain(dates < SPLIT),
        "gain_late": gain(dates >= SPLIT),
        "gain_worst_year_out": min(gain(years != year) for year in years.unique()),
    }
    for name, (column, sign) in FILTERS.items():
        rival = keep_by_filter(column, sign, data, cfg)
        out[f"tstat_{name}"] = difference_tstat(results, kept, rival, dates)
    return out


def checks(row: dict) -> dict[str, bool]:
    """The marks of docs/STRATEGY_PLAN.md for asking about held-out dates."""
    share = row["kept"] / row["trades"]
    return {
        "keeps 30 to 70%, and 300 trades": MIN_SHARE <= share <= MAX_SHARE
        and row["kept"] >= MIN_KEPT,
        "kept trades beat the average stock": min(row["kept_result"], row["kept_dear"]) > 0,
        "gain in both halves and without any year": min(
            row["gain_early"], row["gain_late"], row["gain_worst_year_out"]
        )
        > 0,
        "t of at least 2": min(row["tstat"], *(row[f"tstat_{name}"] for name in FILTERS))
        >= MIN_TSTAT,
    }


def load_pickers(path: Path) -> list[Picker]:
    """PICKERS from an experiment file. ValueError if two share a name."""
    pickers = runpy.run_path(str(path))["PICKERS"]
    if len({picker.name for picker in pickers}) < len(pickers):
        raise ValueError(f"{path}: two models share a name")
    return pickers


def read_tries(path: Path = RESULTS) -> pd.DataFrame:
    """Every try so far, in the order they were made; empty if there are none."""
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["strategy", "name"])


def _try(strategy: str, picker: Picker, data: TradeData, cfg: Config) -> dict:
    about = {"strategy": strategy, "name": picker.name}
    about |= {"inputs": picker.inputs, "target": picker.target}
    row = summarise(keep_by_model(picker, data, cfg), data, cfg)
    return about | row | {"passed": all(checks(row).values())}


def run(
    strategy: str,
    pickers: list[Picker],
    data: TradeData,
    cfg: Config,
    jobs: int = 1,
    results: Path = RESULTS,
) -> pd.DataFrame:
    """Score every model not yet tried on the strategy, save each try, and return them all."""
    past = read_tries(results)
    done = set(past.loc[past["strategy"] == strategy, "name"])
    rows = Parallel(n_jobs=jobs)(
        delayed(_try)(strategy, picker, data, cfg) for picker in pickers if picker.name not in done
    )
    if rows:
        table = pd.DataFrame(rows)
        table.to_csv(
            results, mode="a", header=not results.exists(), index=False, float_format="%.6g"
        )
    tries = read_tries(results)
    return tries[tries["strategy"] == strategy].sort_values("tstat", ascending=False)
