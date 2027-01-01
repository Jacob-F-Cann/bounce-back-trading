"""Inputs for the model search inspired by published quant strategies, in groups.

The strategies trade. These inputs only help to forecast how much a stock will move. Sources are
in docs/QUANT_IDEAS.md and docs/VOLATILITY_SEARCH.md.
"""

import numpy as np
import pandas as pd

from stockrec.features import ANNUAL, MAX_FILL, wide_close
from stockrec.night import History

VIX = "^VIX"
YEAR, QUARTER, MONTH, WEEK = 252, 63, 21, 5
SLACK = 3  # days that a report may miss its expected week by

# Inputs that are ranked among the stocks of each date.
RANKED = {
    "own": ["own_vol_21", "own_vol_63", "own_share", "own_stretch", "down_beta"],
    "trend": ["trend_21", "trend_63", "trend_252", "trend_size", "trend_clean"],
    "seasons": ["season_max", "season_excess"],
    "expected": [
        *(f"quiet_{days}" for days in (MONTH, QUARTER, YEAR)),
        *(f"expected_{days}" for days in (MONTH, QUARTER, YEAR)),
    ],
    "week": [f"week_{days}" for days in (MONTH, QUARTER, YEAR)],
}
# Inputs that keep their size: one value per date.
RAW = {"vix": ["vix_level", "vix_change", "vix_premium", "vix_to_high"]}


def _rolling(table, days: int):
    return table.rolling(days, min_periods=max(days * 2 // 3, 2))


def _own_inputs(returns: pd.DataFrame, spy: pd.Series) -> dict:
    """The part of a stock's moves that SPY does not explain (Avellaneda and Lee), and its beta
    on days when SPY falls (after Frazzini and Pedersen)."""
    beta = _rolling(returns, 63).cov(spy).div(_rolling(spy, 63).var(), axis=0)
    own = returns - beta.mul(spy, axis=0)
    own_vol = _rolling(own, 63).std()
    falls = spy.where(spy < 0)
    down = returns.where(spy < 0)
    return {
        "own_vol_21": _rolling(own, 21).std(),
        "own_vol_63": own_vol,
        "own_share": own_vol / _rolling(returns, 63).std(),
        "own_stretch": (_rolling(own, 21).sum() / own_vol).abs(),
        "down_beta": down.rolling(YEAR, min_periods=60)
        .cov(falls)
        .div(falls.rolling(YEAR, min_periods=60).var(), axis=0),
    }


def _trend_inputs(close: pd.DataFrame, returns: pd.DataFrame) -> dict:
    """Past return for its volatility over 1, 3 and 12 months (Moskowitz, Ooi and Pedersen)."""
    vol = _rolling(returns, 63).std()
    out = {
        f"trend_{days}": np.log(close / close.shift(days)) / (vol * np.sqrt(days))
        for days in (21, 63, YEAR)
    }
    out["trend_size"] = out["trend_63"].abs()
    # 1 if every day went the same way, near 0 if the price went back and forth.
    out["trend_clean"] = (close - close.shift(21)).abs() / _rolling(close.diff().abs(), 21).sum()
    return out


def _season_inputs(returns: pd.DataFrame) -> dict:
    """The largest move in the coming week of the year, in each of the last three years."""
    largest = returns.abs().rolling(6, min_periods=4).max()
    # The window ends six trading days after today's place in the calendar, but a year or more ago.
    past = [largest.shift(YEAR * years - 6).to_numpy() for years in (1, 2, 3)]
    counts = np.isfinite(past).sum(axis=0)
    mean = np.nansum(past, axis=0) / np.where(counts > 0, counts, np.nan)
    season = pd.DataFrame(mean, returns.index, returns.columns)
    return {"season_max": season, "season_excess": season / _rolling(returns, YEAR).std()}


def _report_due(reported: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """1 if a report's reaction is expected from `first` to `last` trading days ahead.

    Companies report at about the same time each year. Without a report in the past year's
    window to go by, a stock in its first year is expected to report once a quarter.
    """
    yearly, quarterly = (
        reported.shift(days - last).rolling(last - first + 1).max() for days in (YEAR, QUARTER)
    )
    return yearly.where(reported.cumsum().shift(YEAR - last) > 0, quarterly).fillna(0.0)


def _expected_inputs(returns: pd.DataFrame, since: pd.DataFrame) -> dict:
    """Volatility without the reactions to reports, and with the next one if it is due.

    Keeping such jumps apart follows Andersen, Bollerslev and Diebold (2007). `since` is 0 on
    the second of the two closes that can hold a reaction, so both days are known by then.
    """
    squares = returns**2
    reported = since.eq(0).astype("float64")
    reactions = (squares + squares.shift(1)).where(since.eq(0))
    usual = pd.DataFrame(
        {
            ticker: own.dropna().rolling(8, min_periods=2).mean().reindex(own.index)
            for ticker, own in reactions.items()
        }
    ).ffill()
    # Both outcomes start with the close two days ahead.
    due_month = _report_due(reported, 2, MONTH + 1)
    due_week = _report_due(reported, 2 - SLACK, WEEK + 1 + SLACK)
    out = {}
    for days in (MONTH, QUARTER, YEAR):
        # Both days of a reaction are inside the window if the second is not its first day.
        in_reports = reactions.fillna(0.0).rolling(days - 1, min_periods=1).sum()
        n_quiet = (
            squares.rolling(days).count() - 2 * reported.rolling(days - 1, min_periods=1).sum()
        )
        total = _rolling(squares, days).mean() * squares.rolling(days).count()
        quiet = (total - in_reports).clip(lower=0.0) / n_quiet.where(n_quiet > 0)
        reaction = usual.fillna(2 * quiet)
        month = ((MONTH - 2 * due_month) * quiet + due_month * reaction) / MONTH
        week = ((WEEK - 2 * due_week) * quiet + due_week * reaction) / WEEK
        out[f"quiet_{days}"] = np.sqrt(quiet)
        out[f"expected_{days}"], out[f"week_{days}"] = np.sqrt(month), np.sqrt(week)
    return out


def _vix_inputs(vix: pd.Series, spy: pd.Series) -> pd.DataFrame:
    """The VIX, and its gap to SPY's actual volatility (Bollerslev, Tauchen and Zhou)."""
    level = np.log(vix / 100)
    actual = np.log(_rolling(spy, 21).std() * ANNUAL)
    return pd.DataFrame(
        {
            "vix_level": level,
            "vix_change": level.diff(5),
            "vix_premium": level - actual,
            "vix_to_high": level - _rolling(level, YEAR).max(),
        }
    )


def quant_inputs(history: History, benchmark: str, vix: pd.Series) -> pd.DataFrame:
    """Every input in RANKED and RAW for each date and stock, unranked; NaN where unknown."""
    calendar = history.calendar
    close = wide_close(history.prices, calendar).ffill(limit=MAX_FILL)
    returns = close.pct_change(fill_method=None)
    spy = returns.pop(benchmark)
    close = close.drop(columns=benchmark)

    since = history.features["since"].unstack("ticker").reindex(calendar)[close.columns]
    tables = _own_inputs(returns, spy) | _trend_inputs(close, returns) | _season_inputs(returns)
    tables |= _expected_inputs(returns, since)
    vix = vix.reindex(calendar).ffill(limit=MAX_FILL)
    market = _vix_inputs(vix, spy)
    index = pd.MultiIndex.from_product([calendar, close.columns], names=["date", "ticker"])
    columns = {
        name: table[close.columns].where(close.notna()).to_numpy().ravel()
        for name, table in tables.items()
    }
    columns |= {name: np.repeat(market[name].to_numpy(), close.shape[1]) for name in market}
    return pd.DataFrame(columns, index=index).replace([np.inf, -np.inf], np.nan)
