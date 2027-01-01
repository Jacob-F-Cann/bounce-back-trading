"""How the app's models did in calm and stormy markets, for docs/CALM_AND_STORMY.md."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from stockrec.config import Config
from stockrec.evaluate import flag_top
from stockrec.features import ANNUAL, get_calendar, make_jump_labels, make_labels
from stockrec.jump import evaluate_jump, jump_features
from stockrec.risk import evaluate_risk, gate_rows

LAST_DAY = "2017-12-31"  # later prices are cut off before anything else
WINDOW = 63
STATES = ["calm", "middle", "stormy"]
MEASURES = ["auc", "gain", "hit_rate", "base_rate"]
COMPARED = ["auc", "gain"]
BLOCK_DATES = {"jump": 26, "risk": 6}  # half a year of test dates
DRAWS = 2000
FEWEST_DATES = 24
RESULTS = Path("docs/market_results.csv")


class Comparison(NamedTuple):
    difference: float  # stormy minus calm
    low: float  # its 99% range
    high: float
    first_half: float
    second_half: float
    clear: bool


def market_states(benchmark_close: pd.Series) -> pd.Series:
    """calm, middle or stormy for each day, from the volatility known at its close."""
    volatility = benchmark_close.pct_change(fill_method=None).rolling(WINDOW).std() * ANNUAL
    place = volatility.expanding().rank(pct=True).dropna()
    return pd.cut(place, [0, 1 / 3, 2 / 3, 1], labels=STATES).astype("str")


def _by_date(scored: pd.DataFrame, daily: pd.DataFrame, rule: str, outcome: str, cfg: Config):
    """MEASURES for each test date."""
    flagged = flag_top(scored["model"], cfg)
    out = pd.DataFrame({"auc": daily["auc_model"]})
    out["gain"] = daily["auc_model"] - daily[f"auc_{rule}"]
    out["hit_rate"] = scored.loc[flagged, outcome].groupby(level="date").mean()
    out["base_rate"] = scored[outcome].groupby(level="date").mean()
    return out


def daily_measures(
    prices: pd.DataFrame, earnings: pd.DataFrame, saved: dict[str, pd.DataFrame], cfg: Config
) -> dict[str, pd.DataFrame]:
    """MEASURES and `state` by test date for "jump" and "risk", with nothing after LAST_DAY."""
    prices = prices[prices.index.get_level_values("date") <= LAST_DAY]
    saved = {
        name: rows[rows.index.get_level_values("date") <= LAST_DAY] for name, rows in saved.items()
    }
    features = jump_features(prices, earnings, cfg)
    jump_labels = make_jump_labels(prices, cfg.benchmark, cfg.jump_horizon, cfg.jump_size)
    jumps = evaluate_jump(saved["jump"], jump_labels, features, cfg)
    labels = make_labels(prices, cfg.benchmark, cfg.horizon)
    risks = evaluate_risk(gate_rows(saved["risk"], cfg), labels, features, cfg)
    tables = {
        "jump": _by_date(jumps.scored, jumps.by_date, "hand2", "jump", cfg),
        "risk": _by_date(risks.scored, risks.by_date, "vol_63", "high_vol", cfg),
    }
    close = (
        prices["close"]
        .xs(cfg.benchmark, level="ticker")
        .reindex(get_calendar(prices, cfg.benchmark))
    )
    states = market_states(close)
    return {name: table.assign(state=states.reindex(table.index)) for name, table in tables.items()}


def _difference(values: np.ndarray, stormy: np.ndarray, calm: np.ndarray) -> float:
    if not stormy.any() or not calm.any():
        return np.nan
    return float(values[stormy].mean() - values[calm].mean())


def compare(table: pd.DataFrame, measure: str, block: int) -> Comparison:
    """Stormy minus calm, with a range from redrawing blocks of neighbouring dates."""
    rows = table.sort_index()
    values = rows[measure].to_numpy()
    stormy, calm = (rows["state"] == "stormy").to_numpy(), (rows["state"] == "calm").to_numpy()
    n, half = len(rows), len(rows) // 2
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(DRAWS):
        starts = rng.integers(0, n, size=-(-n // block))
        picked = ((starts[:, None] + np.arange(block)) % n).ravel()[:n]
        draws.append(_difference(values[picked], stormy[picked], calm[picked]))
    low, high = np.nanquantile(draws, [0.005, 0.995])
    difference = _difference(values, stormy, calm)
    first = _difference(values[:half], stormy[:half], calm[:half])
    second = _difference(values[half:], stormy[half:], calm[half:])
    clear = (
        min(stormy.sum(), calm.sum()) >= FEWEST_DATES
        and (low > 0 or high < 0)
        and np.sign(first) == np.sign(second) == np.sign(difference)
    )
    return Comparison(difference, float(low), float(high), first, second, bool(clear))


def averages(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """`dates` and the mean of MEASURES by model and state."""
    out = {}
    for name, table in tables.items():
        groups = table.groupby("state")[MEASURES]
        means = groups.mean()
        means.insert(0, "dates", groups.size())
        out[name] = means.reindex(STATES)
    return pd.concat(out, names=["model", "state"])


def comparisons(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every planned comparison, by model and measure."""
    rows = {
        (name, measure): compare(table, measure, BLOCK_DATES[name])._asdict()
        for name, table in tables.items()
        for measure in COMPARED
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["model", "measure"])
