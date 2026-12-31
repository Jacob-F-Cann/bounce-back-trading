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

# Inputs that are ranked among the stocks of each date.
RANKED = {
    "own": ["own_vol_21", "own_vol_63", "own_share", "own_stretch", "down_beta"],
    "trend": ["trend_21", "trend_63", "trend_252", "trend_size", "trend_clean"],
    "alphas": ["volume_link", "volume_high", "body_share", "body_swing", "high_swing"],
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
    tables |= _alpha_inputs(bars, returns)
    market = _vix_inputs(vix.reindex(calendar).ffill(limit=MAX_FILL), spy)
    index = pd.MultiIndex.from_product([calendar, close.columns], names=["date", "ticker"])
    columns = {
        name: table[close.columns].where(close.notna()).to_numpy().ravel()
        for name, table in tables.items()
    }
    columns |= {name: np.repeat(market[name].to_numpy(), close.shape[1]) for name in market}
    return pd.DataFrame(columns, index=index).replace([np.inf, -np.inf], np.nan)
