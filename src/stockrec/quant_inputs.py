"""Inputs for the model search inspired by published quant strategies, in groups.

The strategies trade. These inputs only help to forecast how much a stock will move. Sources are
in docs/QUANT_IDEAS.md.
"""

import numpy as np
import pandas as pd

from stockrec.features import ANNUAL, MAX_FILL, wide_close
from stockrec.night import History

VIX = "^VIX"
YEAR = 252
N_FACTORS, FACTOR_UPDATE = 5, 21  # shared movements, and trading days between finding them again

# Inputs that are ranked among the stocks of each date.
RANKED = {
    "own": ["own_vol_21", "own_vol_63", "own_share", "own_stretch", "down_beta"],
    "trend": ["trend_21", "trend_63", "trend_252", "trend_size", "trend_clean"],
    "alphas": ["volume_link", "volume_high", "body_share", "body_swing", "high_swing"],
    "shape": ["skew_63", "top_days_63", "down_share_63", "range_swing_63", "echo_63"],
    "factors": ["factor_own_share", "factor_own_vol", "factor_first"],
    "links": ["vix_beta", "spy_link"],
    "seasons": ["season_max", "season_excess"],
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


def _alpha_inputs(bars: dict[str, pd.DataFrame], returns: pd.DataFrame) -> dict:
    """Price and volume patterns after formulas 2, 44, 101, 18 and 40 of WorldQuant's 101."""
    volume = np.log(bars["volume"].where(bars["volume"] > 0))
    body = bars["close"] / bars["open"] - 1
    spread = (bars["high"] - bars["low"]) / bars["open"]
    return {
        "volume_link": _rolling(volume.diff(), 21).corr(returns.abs()),
        "volume_high": _rolling(np.log(bars["high"]), 10).corr(volume),
        "body_share": _rolling(body / spread.where(spread > 0), 5).mean(),
        "body_swing": _rolling(body, 10).std(),
        "high_swing": _rolling(np.log(bars["high"]), 10).std(),
    }


def _shape_inputs(returns: pd.DataFrame, bars: dict[str, pd.DataFrame]) -> dict:
    """What a stock's volatility is made of: few or many days, falls or rises, steady or not."""
    squares = returns**2
    total = _rolling(squares, 63).sum()
    size = returns.abs()
    spread = np.log(bars["high"] / bars["low"])
    return {
        "skew_63": _rolling(returns, 63).skew(),
        "top_days_63": _rolling(squares, 63).max() / total,
        "down_share_63": _rolling(squares.where(returns < 0, 0.0).where(returns.notna()), 63).sum()
        / total,
        "range_swing_63": _rolling(np.log(spread.where(spread > 0)), 63).std(),
        "echo_63": _rolling(size, 63).corr(size.shift(1)),
    }


def _factor_inputs(returns: pd.DataFrame) -> dict:
    """How much of each stock's moves the stocks' N_FACTORS main shared movements leave over
    (the eigenportfolios of Avellaneda and Lee). The movements are found from the past year only.
    """
    values = returns.to_numpy()
    own = np.full(values.shape, np.nan)
    share, first = own.copy(), own.copy()
    for start in range(YEAR, len(values), FACTOR_UPDATE):
        past = values[start - YEAR + 1 : start + 1]
        known = np.isfinite(past).sum(axis=0) >= YEAR * 2 // 3
        mean, spread = np.nanmean(past[:, known], axis=0), np.nanstd(past[:, known], axis=0)
        scaled = np.nan_to_num((past[:, known] - mean) / spread)
        _, strength, parts = np.linalg.svd(scaled, full_matrices=False)
        parts = parts[:N_FACTORS]
        explained = (strength[:N_FACTORS, None] * parts) ** 2
        block = slice(start, start + FACTOR_UPDATE)
        rows = np.arange(len(values))[block, None]
        columns = np.flatnonzero(known)
        today = np.nan_to_num((values[rows, columns] - mean) / spread)
        own[rows, columns] = (today - today @ parts.T @ parts) * spread
        share[rows, columns] = 1 - explained.sum(axis=0) / (scaled**2).sum(axis=0)
        first[rows, columns] = np.abs(parts[0])
    tables = {"own": own, "share": share, "first": first}
    tables = {k: pd.DataFrame(v, returns.index, returns.columns) for k, v in tables.items()}
    return {
        "factor_own_share": tables["share"],
        "factor_own_vol": _rolling(tables["own"], 21).std(),
        "factor_first": tables["first"],
    }


def _link_inputs(returns: pd.DataFrame, spy: pd.Series, vix: pd.Series) -> dict:
    """How a stock moves with changes in the VIX over a year, and with SPY lately."""
    change = np.log(vix).diff()
    return {
        "vix_beta": _rolling(returns, YEAR).cov(change).div(_rolling(change, YEAR).var(), axis=0),
        "spy_link": _rolling(returns, 21).corr(spy),
    }


def _season_inputs(returns: pd.DataFrame) -> dict:
    """The largest move in the coming week of the year, in each of the last three years."""
    largest = returns.abs().rolling(6, min_periods=4).max()
    # The window ends six trading days after today's place in the calendar, but a year or more ago.
    past = [largest.shift(YEAR * years - 6).to_numpy() for years in (1, 2, 3)]
    counts = np.isfinite(past).sum(axis=0)
    mean = np.nansum(past, axis=0) / np.where(counts > 0, counts, np.nan)
    season = pd.DataFrame(mean, returns.index, returns.columns)
    return {"season_max": season, "season_excess": season / _rolling(returns, YEAR).std()}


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
    names = ["open", "high", "low", "volume"]
    bars = {name: history.prices[name].unstack("ticker").reindex(calendar) for name in names}
    bars["close"] = wide_close(history.prices, calendar).ffill(limit=MAX_FILL)
    spy = bars["close"][benchmark].pct_change(fill_method=None)
    bars = {name: table.drop(columns=benchmark) for name, table in bars.items()}
    close = bars["close"]
    returns = close.pct_change(fill_method=None)

    tables = _own_inputs(returns, spy) | _trend_inputs(close, returns)
    vix = vix.reindex(calendar).ffill(limit=MAX_FILL)
    tables |= _alpha_inputs(bars, returns) | _shape_inputs(returns, bars)
    tables |= _factor_inputs(returns) | _link_inputs(returns, spy, vix) | _season_inputs(returns)
    market = _vix_inputs(vix, spy)
    index = pd.MultiIndex.from_product([calendar, close.columns], names=["date", "ticker"])
    columns = {
        name: table[close.columns].where(close.notna()).to_numpy().ravel()
        for name, table in tables.items()
    }
    columns |= {name: np.repeat(market[name].to_numpy(), close.shape[1]) for name in market}
    return pd.DataFrame(columns, index=index).replace([np.inf, -np.inf], np.nan)
