"""More inputs for the model search, in groups, from prices and filing dates known at each close."""

import numpy as np
import pandas as pd

from stockrec.features import MAX_FILL, wide_close
from stockrec.night import History

BIG = 0.05  # a move this large counts as a 5% day
YEAR, QUARTER = 252, 63  # trading days between reports, for the same quarter and for the next
MAX_WAIT = 70  # days until a report are not counted beyond this
N_PEERS, PEER_WINDOW, PEER_UPDATE = 10, 252, 21

# Inputs that are ranked among the stocks of each date.
RANKED = {
    "reports": ["report_last", "report_largest", "report_usual", "report_excess"],
    "moves": ["jumps_21", "jumps_63", "jumps_252", "since_jump", "max_21", "vol_fast", "vol_turn"],
    "gaps": ["gap_vol_21", "gap_vol_63", "gap_largest", "gap_share", "range_5", "range_turn"],
    "volume": ["volume_today", "volume_peak", "volume_swing", "illiquid_63"],
    "peers": ["peer_max5", "peer_vol", "peer_jumps", "peer_report", "peer_link", "vol_to_peers"],
}
# Inputs that keep their size: days, or how a stock or the market compares with other times.
RAW = {
    "timing": ["to_yearly", "to_quarterly", "days_since_report"],
    "sizes": ["size_vol_21", "size_vol_252", "size_range_5", "size_max5", "size_report"],
    "spy": ["spy_vol_5", "spy_vol_21", "spy_vol_63", "spy_max5", "spy_gap_21", "spy_drop"],
    "crowd": ["crowd_spread", "crowd_link", "crowd_reported"],
}


def _wide(prices: pd.DataFrame, column: str, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    return prices[column].unstack("ticker").reindex(calendar)


def _rolling(table, days: int):
    """Rolling windows that accept a few missing days."""
    return table.rolling(days, min_periods=max(days * 2 // 3, 2))


def _report_inputs(close: pd.DataFrame, since: pd.DataFrame, vol: pd.DataFrame) -> dict:
    """Past reactions to reports, and days until the next one is expected.

    `since` is 0 on the first close that surely holds the reaction, one day after the filing.
    """
    known = since.eq(0)
    moves = (close / close.shift(2) - 1).abs().where(known)
    largest, usual = {}, {}
    to_yearly = np.full(close.shape, np.nan)
    days = np.arange(len(close))
    for column, ticker in enumerate(close.columns):
        own = moves[ticker].dropna()
        largest[ticker] = own.rolling(8, min_periods=2).max().reindex(close.index)
        usual[ticker] = own.rolling(12, min_periods=2).median().reindex(close.index)
        expected = np.flatnonzero(known[ticker]) - 1 + YEAR
        if len(expected):
            following = np.searchsorted(expected, days, side="right")
            ahead = np.append(expected, days[-1] + 10 * YEAR)[following] - days
            to_yearly[:, column] = ahead
    out = {
        "report_last": moves.ffill(),
        "report_largest": pd.DataFrame(largest).ffill(),
        "report_usual": pd.DataFrame(usual).ffill(),
    }
    out["report_excess"] = out["report_usual"] / vol
    seen = since.notna()
    yearly = pd.DataFrame(to_yearly, close.index, close.columns)
    out["to_yearly"] = yearly.clip(upper=MAX_WAIT).where(seen)
    out["to_quarterly"] = (QUARTER - 1 - since).clip(-10, MAX_WAIT)
    out["days_since_report"] = since.clip(upper=MAX_WAIT)
    out["size_report"] = np.log(out["report_usual"] + 0.001)
    return out


def _move_inputs(returns: pd.DataFrame) -> dict:
    """How often, how lately and how strongly a stock has moved."""
    size = returns.abs()
    big = size.ge(BIG).astype(float).where(returns.notna())
    days = pd.DataFrame(
        np.arange(len(returns))[:, None].repeat(returns.shape[1], axis=1),
        returns.index,
        returns.columns,
    )
    fast = np.sqrt((returns**2).ewm(halflife=5, min_periods=10, ignore_na=True).mean())
    out = {f"jumps_{n}": _rolling(big, n).sum() for n in (21, 63, 252)}
    out["since_jump"] = days - days.where(big.eq(1)).ffill().fillna(-1)
    out["max_21"] = _rolling(size, 21).max()
    out["vol_fast"] = fast
    out["vol_turn"] = fast / _rolling(returns, 63).std()
    return out


def _gap_inputs(gaps: pd.DataFrame, returns: pd.DataFrame, spread: pd.DataFrame) -> dict:
    """Overnight gaps, and the lately seen range between the day's high and low."""
    short, long = (np.sqrt(_rolling(spread, days).mean()) for days in (5, 63))
    return {
        "gap_vol_21": _rolling(gaps, 21).std(),
        "gap_vol_63": _rolling(gaps, 63).std(),
        "gap_largest": _rolling(gaps.abs(), 21).max(),
        "gap_share": _rolling(gaps, 63).var() / _rolling(returns, 63).var(),
        "range_5": short,
        "range_turn": short / long,
        "size_range_5": np.log(short + 0.001),
    }


def _volume_inputs(volume: pd.DataFrame, close: pd.DataFrame, returns: pd.DataFrame) -> dict:
    """How unusual the trading volume is, and how much a dollar traded moves the price."""
    logs = np.log(volume.where(volume > 0))
    traded = close * volume.where(volume > 0)
    surprise = logs - _rolling(logs, 63).mean()
    return {
        "volume_today": surprise,
        "volume_peak": _rolling(surprise, 5).max(),
        "volume_swing": _rolling(logs, 63).std(),
        "illiquid_63": np.log(_rolling(returns.abs() / traded, 63).mean()),
    }


def _peers(returns: pd.DataFrame, end: int) -> tuple[np.ndarray, np.ndarray]:
    """Each stock's N_PEERS closest stocks over the year to position `end`, and how close.

    Weights are 1 for a peer and 0 otherwise. Closeness is the correlation of the returns that
    remain after the average stock's return is taken away.
    """
    window = returns.iloc[end - PEER_WINDOW + 1 : end + 1]
    window = window.sub(window.mean(axis=1), axis=0)
    links = window.corr(min_periods=PEER_WINDOW * 2 // 3).to_numpy(copy=True)
    np.fill_diagonal(links, np.nan)
    ranks = pd.DataFrame(-links).rank(axis=1, method="first").to_numpy()
    weights = (ranks <= N_PEERS).astype(float)
    counts = weights.sum(axis=1)
    closeness = np.nansum(links * weights, axis=1) / np.where(counts > 0, counts, np.nan)
    return weights, closeness


def _peer_inputs(returns: pd.DataFrame, vol: pd.DataFrame, reactions: pd.DataFrame) -> dict:
    """What the stocks that usually move with this one have been doing. Peers change monthly."""
    size = returns.abs()
    sources = {
        "peer_max5": _rolling(size, 5).max(),
        "peer_vol": vol,
        "peer_jumps": _rolling(size.ge(BIG).astype(float), 5).sum(),
        "peer_report": reactions,
    }
    out = {name: np.full(returns.shape, np.nan) for name in [*sources, "peer_link"]}
    for start in range(PEER_WINDOW, len(returns), PEER_UPDATE):
        weights, closeness = _peers(returns, start)
        block = slice(start, start + PEER_UPDATE)
        out["peer_link"][block] = closeness
        for name, source in sources.items():
            values = source.iloc[block].to_numpy()
            known = np.isfinite(values).astype(float)
            counts = known @ weights.T
            totals = np.nan_to_num(values) @ weights.T
            out[name][block] = totals / np.where(counts > 0, counts, np.nan)
    tables = {k: pd.DataFrame(v, returns.index, returns.columns) for k, v in out.items()}
    tables["vol_to_peers"] = vol / tables["peer_vol"]
    return tables


def _market_inputs(
    spy: pd.DataFrame, returns: pd.DataFrame, vol: pd.DataFrame, since: pd.DataFrame
) -> pd.DataFrame:
    """One value per date: how SPY behaves, and how the stocks move together."""
    change = spy["close"].pct_change(fill_method=None)
    gap = spy["open"] / spy["close"].shift(1) - 1
    out = pd.DataFrame({f"spy_vol_{n}": _rolling(change, n).std() for n in (5, 21, 63)})
    out["spy_max5"] = _rolling(change.abs(), 5).max()
    out["spy_gap_21"] = _rolling(gap, 21).std()
    out["spy_drop"] = spy["close"] / spy["close"].rolling(252, min_periods=21).max() - 1
    out["crowd_spread"] = _rolling(returns.std(axis=1), 5).mean()
    # Near 1 if all stocks move as one, near 0 if their moves cancel out.
    out["crowd_link"] = _rolling(returns.mean(axis=1), 21).std() / vol.mean(axis=1)
    out["crowd_reported"] = since.le(5).sum(axis=1) / returns.notna().sum(axis=1)
    return out


def extra_inputs(history: History, benchmark: str) -> pd.DataFrame:
    """Every input in RANKED and RAW for each date and stock, unranked; NaN where unknown."""
    calendar, prices = history.calendar, history.prices
    close = wide_close(prices, calendar).ffill(limit=MAX_FILL)
    opening = _wide(prices, "open", calendar)
    spy = pd.DataFrame({"close": close.pop(benchmark), "open": opening.pop(benchmark)})
    volume = _wide(prices, "volume", calendar)[close.columns]
    spread = np.log(_wide(prices, "high", calendar) / _wide(prices, "low", calendar)) ** 2
    since = history.features["since"].unstack("ticker").reindex(calendar)[close.columns]
    since = since.where(close.notna())  # some companies filed before their shares traded

    returns = close.pct_change(fill_method=None)
    gaps = opening / close.shift(1) - 1
    vol = _rolling(returns, 21).std()
    tables = _report_inputs(close, since, _rolling(returns, YEAR).std())
    tables |= _move_inputs(returns)
    tables |= _gap_inputs(gaps, returns, spread[close.columns])
    tables |= _volume_inputs(volume, close, returns)
    recent_reaction = tables["report_last"].where(since.le(5), 0.0).where(since.notna())
    tables |= _peer_inputs(returns, vol, recent_reaction)
    tables["size_vol_21"] = np.log(vol + 0.001)
    tables["size_vol_252"] = np.log(_rolling(returns, YEAR).std() + 0.001)
    tables["size_max5"] = np.log(_rolling(returns.abs(), 5).max() + 0.001)

    index = pd.MultiIndex.from_product([calendar, close.columns], names=["date", "ticker"])
    market = _market_inputs(spy, returns, vol, since)
    columns = {
        name: table.where(close.notna()).to_numpy().ravel() for name, table in tables.items()
    }
    columns |= {name: np.repeat(market[name].to_numpy(), close.shape[1]) for name in market}
    names = [name for group in (RANKED | RAW).values() for name in group]
    return pd.DataFrame(columns, index=index)[names].replace([np.inf, -np.inf], np.nan)
