"""Look-back calculations for display: market summary, returns, ranges and similarity."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from stockrec.features import ANNUAL, MAX_FILL, get_calendar, wide_close

YEAR = 252  # trading days
NEW_HIGH, NEW_LOW = "1-year high", "1-year low"
Z80, Z50 = 1.2816, 0.6745  # two-sided normal quantiles
CONE = {"lo80": -Z80, "lo50": -Z50, "mid": 0.0, "hi50": Z50, "hi80": Z80}
FINGERPRINT = [  # the features that describe one stock at a glance
    "ret_21",
    "ret_63",
    "mom_12_1",
    "vol_63",
    "beta_126",
    "drawdown_252",
    "dist_sma_200",
    "dollar_vol_21",
]


class MarketSummary(NamedTuple):
    rising: float  # share of stocks with a positive return
    median_return: float  # of the stocks
    benchmark_return: float
    frothy_share: float  # share of stocks at or above `frothy_above`


def close_table(prices: pd.DataFrame, benchmark: str) -> pd.DataFrame:
    """Close as dates x tickers on the benchmark calendar; short gaps filled forward only."""
    return close_on(prices, get_calendar(prices, benchmark))


def close_on(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Close as dates x tickers on another market's calendar; short gaps filled forward only."""
    return wide_close(prices, calendar).ffill(limit=MAX_FILL)


def window_returns(close: pd.DataFrame, days: int) -> pd.Series:
    """Return over the last `days` rows; all NaN if the history is too short."""
    if len(close) <= days:
        return pd.Series(np.nan, index=close.columns)
    return close.iloc[-1] / close.iloc[-1 - days] - 1


def recent_volatility(close: pd.DataFrame, days: int = 63) -> pd.Series:
    """Annualised volatility over the last `days` returns; NaN if any is missing."""
    returns = close.pct_change(fill_method=None).tail(days)
    return (returns.std() * ANNUAL).where(returns.notna().sum() == days)


def daily_moves(close: pd.DataFrame, days: int = 63) -> pd.DataFrame:
    """The last day's change per name, beside its usual daily move over the `days` before it."""
    returns = close.pct_change(fill_method=None)
    before = returns.iloc[-1 - days : -1]
    enough = before.notna().sum() >= days // 2
    out = pd.DataFrame({"last": close.iloc[-1], "change": returns.iloc[-1]})
    out["usual"] = before.std().where(enough)
    out["times_usual"] = out["change"] / out["usual"].where(out["usual"] > 0)
    year = close.tail(YEAR)
    full = year.notna().sum() == YEAR
    out["from_high"] = (close.iloc[-1] / year.max() - 1).where(full)
    out["mark"] = ""
    out.loc[full & (close.iloc[-1] == year.max()), "mark"] = NEW_HIGH
    out.loc[full & (close.iloc[-1] == year.min()), "mark"] = NEW_LOW
    return out


def market_summary(
    returns: pd.Series,
    benchmark: str,
    distance_from_average: pd.Series,
    frothy_above: float,
) -> MarketSummary:
    """Breadth of one return window. `returns` includes the benchmark; `distance_from_average`
    is each stock's `dist_sma_200`. Stocks without a distance are left out of `frothy_share`,
    but a stock without a return counts as not rising."""
    stocks = returns.drop(benchmark).dropna()
    distance = distance_from_average.dropna()
    return MarketSummary(
        rising=float((stocks > 0).mean()),
        median_return=float(stocks.median()),
        benchmark_return=float(returns[benchmark]),
        frothy_share=float((distance >= frothy_above).mean()),
    )


def percentile_fingerprint(features_now: pd.DataFrame, ticker: str) -> pd.Series:
    """Where `ticker` sits among all names on each FINGERPRINT feature, 0 to 100."""
    return features_now[FINGERPRINT].rank(pct=True).loc[ticker] * 100


def probability_steps(baseline: float, contributions: pd.Series) -> pd.DataFrame:
    """One stock's log-odds contributions as steps in probability, largest effect first.

    Index as `contributions`; columns before and after. The last `after` is the model's
    probability. Step sizes depend on the order, because log-odds do not add up as percentages.
    """
    ordered = contributions.sort_values(key=abs, ascending=False)
    after = baseline + ordered.cumsum()
    before = after - ordered
    return pd.DataFrame({"before": 1 / (1 + np.exp(-before)), "after": 1 / (1 + np.exp(-after))})


def group_index(close: pd.DataFrame, group: list[str], benchmark: str) -> pd.DataFrame:
    """Equal-weight indexes, 100 on the first row, rebalanced daily."""
    stocks = [t for t in close.columns if t != benchmark]
    ai = [t for t in stocks if t in group]
    rest = [t for t in stocks if t not in group]
    members = {"AI group": ai, "Rest": rest, benchmark: [benchmark]}
    returns = close.pct_change(fill_method=None)
    daily = pd.DataFrame(
        {name: returns[names].mean(axis=1) for name, names in members.items() if names},
        index=close.index,
    ).fillna(0.0)
    daily.iloc[:1] = 0.0
    return 100 * (1 + daily).cumprod()


def drawdown(close):
    """Fall from the highest close so far in the window given (Series or DataFrame)."""
    return close / close.cummax() - 1


def weekly_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """One ticker's daily OHLCV as weeks, dated by the last real trading date in each."""
    days = bars.dropna(subset=["close"])
    how = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    weeks = days.index.to_period("W")
    out = days.groupby(weeks).agg(how)
    out.index = pd.DatetimeIndex(days.index.to_series().groupby(weeks).last(), name="date")
    return out


def spread_cone(close: pd.Series, steps: int = 21, window: int = 63) -> pd.DataFrame:
    """Range that recent volatility implies for each step ahead. No drift: not a forecast."""
    valid = close.dropna()
    if len(valid) < window + 1:
        return pd.DataFrame(columns=list(CONE), dtype="float64")
    sigma = np.log(valid.tail(window + 1)).diff().std()
    spread = sigma * np.sqrt(np.arange(steps + 1))
    return pd.DataFrame({name: valid.iloc[-1] * np.exp(z * spread) for name, z in CONE.items()})


def cone_coverage(close: pd.Series, steps: int = 21, window: int = 63) -> tuple[int, int]:
    """(inside, total): past non-overlapping windows that ended inside their 80% band."""
    valid = close.dropna()
    inside = total = 0
    for start in range(window, len(valid) - steps, steps):
        end = spread_cone(valid.iloc[: start + 1], steps, window).iloc[-1]
        inside += bool(end["lo80"] <= valid.iloc[start + steps] <= end["hi80"])
        total += 1
    return inside, total


def _excess_corr(close: pd.DataFrame, benchmark: str, window: int) -> pd.DataFrame:
    """Correlation of benchmark-excess daily returns over the last `window` rows."""
    returns = close.pct_change(fill_method=None)
    excess = returns.drop(columns=benchmark).sub(returns[benchmark], axis=0).tail(window)
    return excess.corr(min_periods=window // 2)


def closest(close, ticker: str, benchmark: str, n: int = 8, window: int = 126) -> pd.Series:
    """The `n` names that have moved most like `ticker`, highest correlation first."""
    corr = _excess_corr(close, benchmark, window)
    if ticker not in corr:
        return pd.Series(dtype="float64")
    return corr[ticker].drop(ticker).dropna().nlargest(n)


def cluster_corr(close, tickers: list[str], benchmark: str, window: int = 126) -> pd.DataFrame:
    """Correlation matrix of `tickers`, ordered so that similar names sit together."""
    names = [t for t in dict.fromkeys(tickers) if t in close.columns and t != benchmark]
    corr = _excess_corr(close[[*names, benchmark]], benchmark, window)
    corr = corr.dropna(how="all").dropna(axis=1, how="all")
    if len(corr) < 3:
        return corr
    distance = 1 - corr.fillna(0.0).to_numpy(copy=True)
    np.fill_diagonal(distance, 0.0)
    order = leaves_list(
        linkage(squareform(distance, checks=False), "average", optimal_ordering=True)
    )
    return corr.iloc[order, order]
