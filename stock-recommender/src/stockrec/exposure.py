"""What a list of names depends on: groups that move together, and sensitivity to yardsticks.

Describes the past two years of weekly moves. Nothing here is a forecast or feeds a model.
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

STEP = 5  # trading days in a "week"; daily moves mislead when markets close at different hours
WEEKS = 104
MIN_WEEKS = 52
SAME_BET = 0.5  # average correlation, either sign, at which names count as one group
CONFIDENCE = 0.99  # high, because hundreds of sensitivities are measured at once
MARKET, TECHNOLOGY, DOLLAR = "Market", "Tech", "USD"
YARDSTICKS = {
    MARKET: "SPY",
    TECHNOLOGY: "QQQ",
    "Gold": "GC=F",
    "Bonds": "TLT",
    DOLLAR: "CAD=X",  # in Canadian dollars
    "Bitcoin": "BTC-USD",
}


def weekly_returns(close: pd.DataFrame) -> pd.DataFrame:
    """Returns over the last WEEKS blocks of STEP rows, counted back from the last row."""
    return close.iloc[::-STEP].iloc[::-1].pct_change(fill_method=None).tail(WEEKS)


def overlapping_returns(close: pd.DataFrame) -> pd.DataFrame:
    """The STEP-day return ending on every day of the same period, for `group_names`.

    Correlations from these do not depend on which day the weeks are counted from.
    """
    return close.pct_change(STEP, fill_method=None).tail(WEEKS * STEP)


def with_enough_history(returns: pd.DataFrame) -> pd.DataFrame:
    """The columns with at least MIN_WEEKS returns that are not all the same."""
    return returns.loc[:, (returns.notna().sum() >= MIN_WEEKS) & (returns.std() > 0)]


def group_names(returns: pd.DataFrame, same_bet: float = SAME_BET) -> pd.DataFrame:
    """Group names whose returns move together, or in opposite directions.

    Index as the columns of `returns`. `group` counts from 1, the largest. `link` is the average
    correlation with the rest of the group, NaN for a name on its own; below zero, the name
    moves against the others.
    """
    corr = returns.corr().fillna(0.0)
    labels = np.ones(len(corr), dtype=int)
    if len(corr) > 1:
        distance = 1 - corr.abs().to_numpy(copy=True)
        np.fill_diagonal(distance, 0.0)
        tree = linkage(squareform(distance, checks=False), "average")
        labels = fcluster(tree, 1 - same_bet, "distance")
    found = pd.Series(labels, index=corr.index)
    members = sorted((list(names.index) for _, names in found.groupby(found)), key=len)[::-1]
    out = pd.DataFrame(index=corr.index, columns=["group", "link"], dtype="float64")
    for number, names in enumerate(members, start=1):
        out.loc[names, "group"] = number
        if len(names) > 1:
            within = corr.loc[names, names]
            out.loc[names, "link"] = (within.sum() - 1) / (len(names) - 1)
    return out.astype({"group": int})


def separate_bets(returns: pd.DataFrame) -> float:
    """How many unrelated names would be as spread out as these, each counted equally."""
    corr = returns.corr().fillna(0.0).to_numpy()
    return len(corr) ** 2 / float((corr**2).sum())


def yardstick_returns(returns: pd.DataFrame, yardsticks: dict[str, str]) -> pd.DataFrame:
    """Weekly returns by yardstick name, for those with enough history.

    Technology is measured beyond the market, because the two mostly move together.
    """
    usable = with_enough_history(returns)
    found = {name: usable[ticker] for name, ticker in yardsticks.items() if ticker in usable}
    if TECHNOLOGY in found:
        found[TECHNOLOGY] = found[TECHNOLOGY] - found[MARKET]
    return pd.DataFrame(found)


def _fit(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Least squares with a constant: slopes, their HC3 standard errors, and R squared.

    HC3 errors stay honest when some weeks are much wilder than others.
    """
    design = np.column_stack([np.ones(len(y)), x])
    inverse = np.linalg.inv(design.T @ design)
    slopes = inverse @ design.T @ y
    error = y - design @ slopes
    leverage = np.einsum("ij,jk,ik->i", design, inverse, design)
    weighted = design * (error / (1 - leverage))[:, None]
    variance = np.diag(inverse @ (weighted.T @ weighted) @ inverse)
    explained = 1 - (error**2).sum() / ((y - y.mean()) ** 2).sum()
    return slopes[1:], np.sqrt(variance[1:]), float(explained)


def sensitivities(returns: pd.DataFrame, yardsticks: dict[str, str]) -> pd.DataFrame:
    """One row per name and yardstick, all yardsticks measured together.

    `per_point` is the move that came with a 1-point rise in the yardstick, the others
    unchanged; `low` and `high` bound it. `clear` says that the bounds exclude zero. `usual_week`
    is the move that came with a usual weekly rise. `explained` is the share of the name's ups
    and downs that all yardsticks account for. The yardsticks themselves are left out.
    """
    factors = yardstick_returns(returns, yardsticks)
    usual = factors.std()
    rows = []
    for ticker, own in with_enough_history(returns).items():
        shared = factors.assign(own=own).dropna()
        if ticker in yardsticks.values() or len(shared) < MIN_WEEKS:
            continue
        slopes, errors, explained = _fit(
            shared["own"].to_numpy(), shared[factors.columns].to_numpy()
        )
        reach = stats.t.ppf((1 + CONFIDENCE) / 2, len(shared) - len(slopes) - 1) * errors
        for name, slope, margin in zip(factors.columns, slopes, reach, strict=True):
            low, high = slope - margin, slope + margin
            clear = low > 0 or high < 0
            rows.append((ticker, name, slope, low, high, clear, slope * usual[name], explained))
    columns = ["ticker", "yardstick", "per_point", "low", "high", "clear"]
    return pd.DataFrame(rows, columns=[*columns, "usual_week", "explained"])
