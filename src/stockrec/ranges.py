"""Price ranges: how far a stock may be from today's price in a week and in a month.

A model forecasts each stock's volatility. The range is that forecast times the multiples that
held 80% and 95% of outcomes in the training years. See docs/PRICE_RANGES.md.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stockrec.earnings import earnings_features
from stockrec.features import ANNUAL, MAX_FILL, get_calendar, wide_close

HORIZONS = (5, 21)  # trading days
QUANTILES = (0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975)
RANGES = {80: (0.10, 0.90), 95: (0.025, 0.975)}  # percent held: its two ends
YEAR = 252
LOWEST_VOL = 0.03  # a year; keeps the logs finite for a stock that hardly trades
RATIOS = ["vol_5", "vol_21", "vol_252", "range_5", "range_21"]  # each relative to vol_63
MARKET = ["spy_vol_5", "spy_vol_21", "spy_vol_63", "vix"]
INPUTS = ["vol_63", *RATIOS, *MARKET, "ret_21", "spy_ret_21", "known", "due", "due_size"]


def _log_vol(daily: pd.DataFrame, days: int) -> pd.DataFrame:
    """Log of the root mean square daily move, a year's worth."""
    size = np.sqrt((daily**2).rolling(days, min_periods=days * 2 // 3).mean()) * ANNUAL
    return np.log(size.clip(lower=LOWEST_VOL))


def _report_inputs(prices, earnings, benchmark, horizon, vol_63) -> dict[str, pd.DataFrame]:
    """Whether a report is expected in the window, and its usual size next to a usual day."""
    filed = earnings_features(prices, earnings, benchmark, horizon)
    wide = {name: filed[name].unstack("ticker") for name in ("due5", "esize")}
    size = np.log(wide["esize"].clip(lower=0.002) * ANNUAL) - vol_63
    known = size.notna()
    due = wide["due5"].where(known, 0.0)
    return {"known": known.astype("float64"), "due": due, "due_size": due * size.fillna(0.0)}


def range_inputs(
    prices: pd.DataFrame,
    vix: pd.Series,
    earnings: pd.DataFrame,
    benchmark: str,
    horizon: int,
    every: int = 1,
) -> pd.DataFrame:
    """INPUTS for each stock on every `every`th date, known at that close. Complete rows only."""
    calendar = get_calendar(prices, benchmark)
    close = np.log(wide_close(prices, calendar).ffill(limit=MAX_FILL))
    spy = close.pop(benchmark).to_frame()
    daily, spy_daily = close.diff(), spy.diff()
    spread = np.log(prices["high"] / prices["low"]).unstack("ticker").reindex(calendar)
    spread = spread[close.columns] / np.sqrt(4 * np.log(2))  # Parkinson: a range as a volatility

    vol_63 = _log_vol(daily, 63)
    wide = {"vol_63": vol_63}
    wide |= {f"vol_{days}": _log_vol(daily, days) - vol_63 for days in (5, 21, YEAR)}
    wide |= {f"range_{days}": _log_vol(spread, days) - vol_63 for days in (5, 21)}
    wide["ret_21"] = close.diff(21) / np.exp(vol_63)
    wide |= _report_inputs(prices, earnings, benchmark, horizon, vol_63)
    market = {f"spy_vol_{days}": _log_vol(spy_daily, days) for days in (5, 21, 63)}
    market["spy_ret_21"] = spy.diff(21)
    market["vix"] = np.log(vix.reindex(calendar).ffill(limit=MAX_FILL) / 100).to_frame()

    kept = calendar[::every]
    index = pd.MultiIndex.from_product([kept, close.columns], names=["date", "ticker"])
    columns = {}
    for name in INPUTS:
        if name in market:
            values = np.repeat(market[name].loc[kept].to_numpy(), len(close.columns), axis=1)
        else:
            values = wide[name].loc[kept].to_numpy()
        columns[name] = values.ravel().astype("float32")
    return pd.DataFrame(columns, index=index).dropna()


def learn_multiples(moves: pd.Series, vol: np.ndarray, horizon: int) -> np.ndarray:
    """The QUANTILES of past moves, in units of the volatility forecast for the window."""
    return np.quantile(moves / (vol * np.sqrt(horizon / YEAR)), QUANTILES)


def make_ranges(vol: pd.Series, multiples: np.ndarray, horizon: int) -> pd.DataFrame:
    """Log returns at each of QUANTILES, from volatility forecasts."""
    ends = np.outer(vol, multiples) * np.sqrt(horizon / YEAR)
    return pd.DataFrame(ends, index=vol.index, columns=list(QUANTILES))


@dataclass
class RangeModel:
    """A volatility model with the scikit-learn interface, and the multiples learned with it."""

    volatility: Any
    horizon: int
    multiples: np.ndarray | None = None

    def fit(self, inputs: pd.DataFrame, labels: pd.DataFrame) -> "RangeModel":
        """Learn from rows of range_inputs and make_range_labels with the same index."""
        target = np.log(labels["vol"].clip(lower=LOWEST_VOL))
        self.volatility.fit(inputs[INPUTS], target)
        self.multiples = learn_multiples(labels["move"], self.predict_vol(inputs), self.horizon)
        return self

    def predict_vol(self, inputs: pd.DataFrame) -> pd.Series:
        """Forecast volatility, a year's worth."""
        return pd.Series(np.exp(self.volatility.predict(inputs[INPUTS])), index=inputs.index)

    def predict(self, inputs: pd.DataFrame) -> pd.DataFrame:
        return make_ranges(self.predict_vol(inputs), self.multiples, self.horizon)
