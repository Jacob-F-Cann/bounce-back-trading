"""Simulated prices under real tickers, for the public app.

No market data is used. Every number below is a round figure chosen by hand, so that each name
behaves roughly as its kind of company does: how much it swings, what it moves with, and how far
it jumps on earnings. The paths are random and say nothing about the real companies.
"""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
import pandas as pd

from stockrec import exposure, synthetic

BENCHMARK = exposure.YARDSTICKS[exposure.MARKET]
CONFIG = replace(synthetic.CONFIG, benchmark=BENCHMARK)
END = "2026-12-28"
DAYS = 1500
# The first seed whose paths all end between a quarter and five times their start, so that no name
# looks broken. Chosen on that alone, before any model was run on it.
SEED = 6
DRIFT = 0.0003  # the same for every stock, so none is planted as a better buy
MARKET_SWING = 0.009  # typical daily move


class Stock(NamedTuple):
    sector: str
    price: float  # its median over the last year
    beta: float  # move for each 1-point move of the market
    swing: float  # its own typical daily move, beyond the market and its sector
    earnings: float  # typical move after a quarterly filing


SECTOR_SWINGS = {
    "Technology": 0.007,
    "Chips": 0.013,
    "Consumer": 0.005,
    "Staples": 0.006,
    "Banks": 0.009,
    "Health": 0.006,
    "Energy": 0.012,
    "Industry": 0.006,
    "Utilities": 0.008,
}
STOCKS = {
    "AAPL": Stock("Technology", 250, 1.1, 0.010, 0.04),
    "MSFT": Stock("Technology", 450, 1.0, 0.009, 0.04),
    "GOOGL": Stock("Technology", 250, 1.1, 0.012, 0.06),
    "META": Stock("Technology", 650, 1.2, 0.015, 0.10),
    "AMZN": Stock("Technology", 220, 1.2, 0.013, 0.07),
    "CRM": Stock("Technology", 250, 1.2, 0.015, 0.09),
    "PLTR": Stock("Technology", 150, 1.6, 0.032, 0.15),
    "NVDA": Stock("Chips", 180, 1.7, 0.017, 0.08),
    "AMD": Stock("Chips", 200, 1.7, 0.022, 0.10),
    "AVGO": Stock("Chips", 330, 1.4, 0.016, 0.09),
    "INTC": Stock("Chips", 35, 1.2, 0.022, 0.12),
    "MU": Stock("Chips", 200, 1.5, 0.020, 0.08),
    "TSLA": Stock("Consumer", 400, 1.8, 0.028, 0.10),
    "NFLX": Stock("Consumer", 110, 1.1, 0.017, 0.11),
    "DIS": Stock("Consumer", 110, 1.0, 0.012, 0.07),
    "NKE": Stock("Consumer", 70, 1.0, 0.015, 0.10),
    "SBUX": Stock("Consumer", 90, 0.9, 0.013, 0.06),
    "HD": Stock("Consumer", 380, 0.9, 0.009, 0.03),
    "MCD": Stock("Staples", 300, 0.5, 0.008, 0.03),
    "WMT": Stock("Staples", 105, 0.5, 0.009, 0.05),
    "COST": Stock("Staples", 930, 0.7, 0.009, 0.03),
    "KO": Stock("Staples", 70, 0.3, 0.006, 0.02),
    "PEP": Stock("Staples", 145, 0.3, 0.007, 0.03),
    "PG": Stock("Staples", 150, 0.3, 0.006, 0.02),
    "JPM": Stock("Banks", 300, 1.0, 0.007, 0.03),
    "BAC": Stock("Banks", 50, 1.1, 0.008, 0.03),
    "GS": Stock("Banks", 780, 1.2, 0.008, 0.03),
    "JNJ": Stock("Health", 190, 0.3, 0.008, 0.02),
    "PFE": Stock("Health", 25, 0.5, 0.011, 0.03),
    "LLY": Stock("Health", 850, 0.7, 0.017, 0.08),
    "UNH": Stock("Health", 340, 0.6, 0.016, 0.07),
    "XOM": Stock("Energy", 115, 0.6, 0.006, 0.02),
    "CVX": Stock("Energy", 155, 0.6, 0.006, 0.02),
    "CAT": Stock("Industry", 500, 1.1, 0.012, 0.05),
    "BA": Stock("Industry", 210, 1.2, 0.017, 0.05),
    "GE": Stock("Industry", 290, 1.1, 0.012, 0.05),
    "UPS": Stock("Industry", 95, 0.9, 0.012, 0.08),
    "NEE": Stock("Utilities", 80, 0.5, 0.009, 0.03),
    "DUK": Stock("Utilities", 120, 0.3, 0.005, 0.01),
    "SO": Stock("Utilities", 92, 0.3, 0.005, 0.01),
}
STARTING_WATCHLIST = ["AAPL", "NVDA", "TSLA", "JPM", "KO", "PEP"]

# Names outside STOCKS: the other yardsticks, and watchlist names that depend on them.
YARDSTICKS_BY_PRICE = {  # own typical daily move, median price over the last year
    "QQQ": (0.006, 600),
    "GC=F": (0.010, 4000),
    "TLT": (0.007, 90),
    "CAD=X": (0.004, 1.38),
    "BTC-USD": (0.030, 100_000),
}
LINKED = {  # move for each 1-point move of a yardstick, median price over the last year
    "GDX": ({BENCHMARK: 0.5, "GC=F": 1.8}, 80),
    "GDXJ": ({BENCHMARK: 0.5, "GC=F": 1.8}, 100),
    "COIN": ({"BTC-USD": 1.2}, 300),
    "RY.TO": ({BENCHMARK: 0.7, "TLT": 0.5}, 200),
}
LINKED_SWING = 0.008


def make_prices(seed: int = SEED) -> pd.DataFrame:
    """Daily prices of the benchmark and STOCKS, in the schema of data.load_prices."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=END, periods=DAYS).as_unit("ns")
    market = DRIFT + MARKET_SWING * rng.normal(size=DAYS) * _calm_and_storm(rng)
    sectors = {name: rng.normal(0, swing, DAYS) for name, swing in SECTOR_SWINGS.items()}
    frames = [_priced(rng, dates, BENCHMARK, market, 650)]
    for (ticker, stock), filed in zip(sorted(STOCKS.items()), _filing_days(seed), strict=True):
        own = stock.swing * rng.normal(size=DAYS) * _calm_and_storm(rng)
        after = filed[filed < DAYS - 1] + 1
        own[after] += (
            stock.earnings * rng.uniform(0.5, 1.5, len(after)) * rng.choice([-1, 1], len(after))
        )
        returns = DRIFT + stock.beta * (market - DRIFT) + sectors[stock.sector] + own
        frames.append(_priced(rng, dates, ticker, returns, stock.price))
    return pd.concat(frames).sort_index()


def make_earnings(seed: int = SEED) -> pd.DataFrame:
    """The filing dates (ticker, date) after which `make_prices(seed)` has its jumps."""
    dates = pd.bdate_range(end=END, periods=DAYS).as_unit("ns")
    frames = [
        pd.DataFrame({"ticker": ticker, "date": dates[days]})
        for ticker, days in zip(sorted(STOCKS), _filing_days(seed), strict=True)
    ]
    return pd.concat(frames, ignore_index=True)


def make_extra_prices(prices: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """The yardsticks other than the benchmark, and the LINKED names, on the same dates."""
    rng = np.random.default_rng([seed, 2])
    close = prices["close"].xs(BENCHMARK, level="ticker")
    moves = {BENCHMARK: close.pct_change().fillna(0.0).to_numpy()}
    levels = {}
    for ticker, (swing, price) in YARDSTICKS_BY_PRICE.items():
        moves[ticker], levels[ticker] = rng.normal(0, swing, len(close)), price
    technology = exposure.YARDSTICKS[exposure.TECHNOLOGY]
    moves[technology] = moves[technology] + moves[BENCHMARK]
    for ticker, (links, price) in LINKED.items():
        planted = sum(size * moves[yardstick] for yardstick, size in links.items())
        moves[ticker] = planted + rng.normal(0, LINKED_SWING, len(close))
        levels[ticker] = price
    frames = [_priced(rng, close.index, t, moves[t], price) for t, price in levels.items()]
    return pd.concat(frames).sort_index()


def _filing_days(seed: int) -> list[np.ndarray]:
    return synthetic.report_days(len(STOCKS), DAYS, seed)


def _calm_and_storm(rng: np.random.Generator) -> np.ndarray:
    """A slowly changing multiplier near 1: quiet spells and rough ones."""
    return np.exp(0.35 * synthetic.ar1(rng.normal(size=DAYS), 0.98))


def _priced(rng, dates, ticker, returns, price) -> pd.DataFrame:
    """Daily bars scaled to a median close of `price` over the last year."""
    frame = synthetic.bars(rng, dates, ticker, returns, base_volume=2e9 / price)
    columns = ["open", "high", "low", "close"]
    frame[columns] *= price / frame["close"].tail(252).median()
    return frame
