"""Model features and forward-looking labels, computed in wide form (dates x tickers)."""

import numpy as np
import pandas as pd

from stockrec.config import FEATURES

MAX_FILL = 5  # longest price gap, in trading days, that is forward-filled
ANNUAL = np.sqrt(252)


def get_calendar(prices: pd.DataFrame, benchmark: str) -> pd.DatetimeIndex:
    """The benchmark's sorted dates. All day counts are positions in this index."""
    dates = prices.xs(benchmark, level="ticker").index
    return pd.DatetimeIndex(dates, name="date").sort_values()


def _unstacked(column: pd.Series, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """One price column as dates x tickers, always in alphabetical order.

    The order matters: the 5% day model sets training rows aside by position. `unstack` alone
    orders the stocks by first appearance if a cut in the dates left one of them without rows.
    """
    return column.unstack("ticker").sort_index(axis=1).reindex(calendar)


def wide_close(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Close as dates x tickers on `calendar`; gaps stay NaN."""
    return _unstacked(prices["close"], calendar)


def _wide(prices: pd.DataFrame, calendar: pd.DatetimeIndex):
    """Close, volume and squared log(high/low) on the calendar; gaps are never back-filled."""
    raw = wide_close(prices, calendar)
    close = raw.ffill(limit=MAX_FILL)
    filled = raw.isna() & close.notna()
    volume = _unstacked(prices["volume"], calendar).mask(filled, 0.0)
    spread = np.log(prices["high"] / prices["low"]) ** 2
    spread = _unstacked(spread, calendar).mask(filled, 0.0)
    return close, volume, spread


def _to_panel(columns: dict, calendar: pd.DatetimeIndex, tickers: pd.Index) -> pd.DataFrame:
    """Stack wide tables into the full (date, ticker) grid, keeping all-NaN rows."""
    index = pd.MultiIndex.from_product([calendar, tickers], names=["date", "ticker"])
    return pd.DataFrame({k: v.to_numpy().ravel() for k, v in columns.items()}, index=index)


def compute_features(prices: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """FEATURES, dollar_vol_21, vol_252 and range_21 for every date and non-benchmark ticker."""
    calendar = get_calendar(prices, benchmark)
    close, volume, spread = _wide(prices, calendar)
    bench = close.pop(benchmark).pct_change(fill_method=None)
    volume, spread = volume[close.columns], spread[close.columns]
    returns = close.pct_change(fill_method=None)
    dollar = close * volume
    change = close.diff()
    gain = change.clip(lower=0).rolling(14).mean()
    loss = (-change).clip(lower=0).rolling(14).mean()
    with np.errstate(divide="ignore"):  # no trading for 5 days gives log(0)
        volume_trend = np.log(dollar.rolling(5).mean() / dollar.rolling(63).mean())

    wide = {f"ret_{n}": close / close.shift(n) - 1 for n in (5, 21, 63)}
    wide["mom_12_1"] = close.shift(21) / close.shift(252) - 1
    wide["vol_21"] = returns.rolling(21).std() * ANNUAL
    wide["vol_63"] = returns.rolling(63).std() * ANNUAL
    wide["dist_sma_200"] = close / close.rolling(200).mean() - 1
    wide["drawdown_252"] = close / close.rolling(252).max() - 1
    wide["rsi_14"] = (100 * gain / (gain + loss)).mask(gain + loss == 0, 50.0)
    wide["volume_trend"] = volume_trend
    wide["beta_126"] = returns.rolling(126).cov(bench).div(bench.rolling(126).var(), axis=0)
    wide["dollar_vol_21"] = dollar.rolling(21).median()
    wide["vol_252"] = returns.rolling(252).std() * ANNUAL
    wide["range_21"] = np.sqrt(spread.rolling(21).mean())

    # A date without a price (even after filling) has no features at all.
    columns = [*FEATURES, "dollar_vol_21", "vol_252", "range_21"]
    wide = {k: wide[k].where(close.notna()) for k in columns}
    return _to_panel(wide, calendar, close.columns).replace([np.inf, -np.inf], np.nan)


def make_labels(prices: pd.DataFrame, benchmark: str, horizon: int) -> pd.DataFrame:
    """Forward-looking labels. The only code allowed to look ahead.

    For date t, entry is close[t+1] and exit is close[t+1+horizon]. `high_vol` and `dropped`
    look at the closes from t+2 to t+1+horizon.
    """
    calendar = get_calendar(prices, benchmark)
    close, _, _ = _wide(prices, calendar)
    forward = close.shift(-(horizon + 1)) / close.shift(-1) - 1
    bench = forward.pop(benchmark)
    excess = forward.sub(bench, axis=0)
    beat = (excess > 0).astype("float64").where(excess.notna())  # NaN must not become 0
    ends = pd.Series(calendar).shift(-(horizon + 1)).to_numpy()
    label_end = pd.DataFrame({t: ends for t in excess.columns}, index=calendar)
    wide = {"excess_ret": excess, "beat": beat, "label_end": label_end}

    stocks = close[excess.columns]
    # A window ending at t+1+horizon covers t+2 ... t+1+horizon.
    ahead = -(horizon + 1)
    vol = stocks.pct_change(fill_method=None).rolling(horizon).std().shift(ahead)
    wide["high_vol"] = (vol.rank(axis=1, pct=True) > 0.8).astype("float64").where(vol.notna())
    worst = stocks.rolling(horizon).min().shift(ahead) / stocks.shift(-1) - 1
    wide["dropped"] = (worst <= -0.10).astype("float64").where(worst.notna())
    return _to_panel(wide, calendar, excess.columns)


def make_jump_labels(
    prices: pd.DataFrame, benchmark: str, horizon: int, size: float
) -> pd.DataFrame:
    """`jump`: 1.0 if a daily move at closes t+2 ... t+1+horizon is above `size`. Looks ahead."""
    calendar = get_calendar(prices, benchmark)
    close = wide_close(prices, calendar).drop(columns=benchmark)
    moves = close.pct_change(fill_method=None).abs()
    biggest = moves.rolling(horizon, min_periods=1).max().shift(-(horizon + 1))
    observed = close.shift(-(horizon + 1)).notna() & biggest.notna()
    jump = (biggest > size).astype("float64").where(observed)
    return _to_panel({"jump": jump}, calendar, close.columns)


def make_range_labels(prices: pd.DataFrame, benchmark: str, horizon: int) -> pd.DataFrame:
    """`move` and `vol` of the closes from t+1 to t+horizon. Looks ahead.

    `move` is the log return from close[t]. `vol` is the root mean square daily log return,
    a year's worth. A window with a missing close has neither.
    """
    calendar = get_calendar(prices, benchmark)
    close = np.log(wide_close(prices, calendar).drop(columns=benchmark))
    daily = close.diff()
    vol = np.sqrt((daily**2).rolling(horizon).mean()).shift(-horizon) * ANNUAL
    move = (close.shift(-horizon) - close).where(vol.notna())
    return _to_panel({"move": move, "vol": vol}, calendar, close.columns)
