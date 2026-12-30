"""Fake prices and headlines for offline runs and tests."""

from typing import Literal

import numpy as np
import pandas as pd

from stockrec import exposure
from stockrec.accounts import Accounts
from stockrec.config import Config
from stockrec.valuation import Drivers

BENCHMARK = "SYN_MKT"
# Fake prices have no AI era, no sealed test, no survivorship bias and no model designed on them.
CONFIG = Config(
    benchmark=BENCHMARK,
    ai_era_from=None,
    sealed=None,
    risk_design=None,
    trust_return_model=True,
)
# The invented company of make_accounts: its share price, its assumptions, and a loan for the
# refinancing example, because the company itself has no debt.
EXAMPLE_PRICE = 15.0
EXAMPLE_DRIVERS = Drivers(
    growth_early=0.02,
    growth_late=0.02,
    growth_forever=0.02,
    margin=0.16,
    return_on_new=0.15,
    cost_of_equity=0.075,
    dividend_growth=0.02,
    exit_multiple=7.5,
)
EXAMPLE_LOAN = {"debt": 100e6, "interest": 4e6}
# Invented names outside the "universe", so that the demo can show what a watchlist depends on.
YARDSTICKS = {
    exposure.MARKET: BENCHMARK,
    exposure.TECHNOLOGY: "SYN_TECH",
    "Gold": "SYN_GOLD",
    "Bonds": "SYN_BOND",
    exposure.DOLLAR: "SYN_USDCAD",
    "Bitcoin": "SYN_BTC",
}
YARDSTICK_SWINGS = {  # own daily volatility
    "SYN_TECH": 0.006,
    "SYN_GOLD": 0.010,
    "SYN_BOND": 0.007,
    "SYN_USDCAD": 0.004,
    "SYN_BTC": 0.030,
}
EXTRA_LOADINGS = {  # the move planted for each 1-point move of a yardstick
    "SYN_MINER_A": {BENCHMARK: 0.5, "SYN_GOLD": 1.8},
    "SYN_MINER_B": {BENCHMARK: 0.5, "SYN_GOLD": 1.8},
    "SYN_COIN": {"SYN_BTC": 1.2},
    "SYN_BANK.TO": {BENCHMARK: 0.7, "SYN_BOND": 0.5},
    "SYN_NEW": {BENCHMARK: 1.0},
}
NEW_DAYS = 60  # SYN_NEW was listed this recently
PHI = 0.97  # persistence of the latent signal
EDGE = 0.002  # daily return per unit of yesterday's signal, "signal" mode only

TEMPLATES = [
    "{} beats earnings expectations with strong growth",
    "{} wins major contract, shares surge",
    "Analysts upgrade {} on excellent outlook",
    "{} misses earnings, warns of weak demand",
    "{} faces lawsuit over fraud allegations",
    "Analysts downgrade {} as losses worsen",
    "{} to hold annual shareholder meeting",
    "{} publishes quarterly filing",
    "{} announces date of next report",
]


def _bars(rng: np.random.Generator, dates, ticker, returns, base_volume) -> pd.DataFrame:
    """OHLCV for one ticker from its daily close-to-close returns."""
    n = len(dates)
    start = rng.uniform(50, 150)
    close = start * np.cumprod(1 + returns)
    open_ = np.r_[start, close[:-1]] * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": base_volume * rng.lognormal(0, 0.3, n),
        },
        index=pd.MultiIndex.from_product([dates, [ticker]], names=["date", "ticker"]),
    )


def _ar1(shocks: np.ndarray, phi: float) -> np.ndarray:
    """AR(1) series with unit variance, started in its stationary distribution."""
    s = np.empty(len(shocks))
    s[0] = shocks[0]
    for t in range(1, len(shocks)):
        s[t] = phi * s[t - 1] + np.sqrt(1 - phi**2) * shocks[t]
    return s


def _report_days(n_tickers: int, n_days: int, seed: int) -> list[np.ndarray]:
    """Calendar positions of each stock's quarterly filings, a few days either side of regular."""
    rng = np.random.default_rng([seed, 1])
    out = []
    for _ in range(n_tickers):
        days = np.arange(rng.integers(3, 66), n_days, 63)
        days = days + rng.integers(-2, 3, len(days))
        out.append(days[days < n_days])
    return out


def make_earnings(prices: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Fake filing dates (ticker, date). With the same seed they are the days on which the
    full `make_prices("jump", seed=seed)` panel has its shocks."""
    dates = prices.index.get_level_values("date").unique().sort_values()
    tickers = sorted(set(prices.index.get_level_values("ticker")) - {BENCHMARK})
    days = _report_days(len(tickers), len(dates), seed)
    frames = [
        pd.DataFrame({"ticker": t, "date": dates[d]}) for t, d in zip(tickers, days, strict=True)
    ]
    return pd.concat(frames, ignore_index=True)


def _plant_structure(
    idio: np.ndarray,
    mode: str,
    rng: np.random.Generator,
    report_days: np.ndarray,
) -> np.ndarray:
    """Add the predictable volatility of "risk" or "jump" mode to one stock's own returns."""
    n_days = len(idio)
    if mode == "risk":
        # Volatility has a slow and a fast part. A short window sees the fast part but is
        # noisy, a long one sees only the slow part, so a model that mixes windows can
        # beat any single window.
        parts = [_ar1(rng.normal(0, 1, n_days), phi) for phi in (0.995, 0.95)]
        idio = idio * np.exp(0.4 * sum(parts))
    if mode == "jump":
        # Planted: each stock has its own volatility and its own size of earnings move.
        # The move comes the day after the filing, in either direction.
        idio = idio * rng.uniform(0.4, 1.6)
        days = report_days[report_days < n_days - 1] + 1
        size = rng.uniform(0.01, 0.15) * rng.uniform(0.7, 1.3, len(days))
        idio[days] += size * rng.choice([-1.0, 1.0], len(days))
    return idio


def make_prices(
    mode: Literal["noise", "signal", "risk", "jump"],
    n_tickers: int = 40,
    n_days: int = 1500,
    seed: int = 0,
) -> pd.DataFrame:
    """Synthetic price panel: benchmark SYN_MKT plus stocks SYN_001, SYN_002, ..."""
    if mode not in ("noise", "signal", "risk", "jump"):
        raise ValueError(f"mode must be 'noise', 'signal', 'risk' or 'jump', not {mode!r}")
    rng = np.random.default_rng(seed)
    end = "2026-12-31" if mode == "jump" else "2024-12-31"  # recent dates suit the demo
    dates = pd.bdate_range(end=end, periods=n_days).as_unit("ns")
    reports = _report_days(n_tickers, n_days, seed)
    market = rng.normal(0.0003, 0.01, n_days)
    frames = [_bars(rng, dates, BENCHMARK, market, 5e7)]
    for i in range(1, n_tickers + 1):
        # Every stock has beta 1, the same idiosyncratic std and zero alpha. Do not vary
        # these by ticker: that would create real cross-sectional predictability and
        # break the null.
        idio = rng.normal(0, 0.018, n_days)
        signal = _ar1(rng.normal(0, 1, n_days), PHI)
        idio = _plant_structure(idio, mode, rng, reports[i - 1])
        returns = market + idio
        if mode == "signal":
            returns[1:] += EDGE * signal[:-1]
        base_volume = rng.uniform(1e6, 3e6) * np.exp(0.5 * signal)
        frames.append(_bars(rng, dates, f"SYN_{i:03d}", returns, base_volume))
    return pd.concat(frames).sort_index()


def make_extra_prices(prices: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """The yardsticks other than the benchmark, and the names of EXTRA_LOADINGS, on its dates."""
    rng = np.random.default_rng([seed, 2])
    close = prices["close"].xs(BENCHMARK, level="ticker")
    n_days = len(close)
    moves = {BENCHMARK: close.pct_change().fillna(0.0).to_numpy()}
    for ticker, swing in YARDSTICK_SWINGS.items():
        moves[ticker] = rng.normal(0, swing, n_days)
    moves["SYN_TECH"] = moves["SYN_TECH"] + moves[BENCHMARK]
    for ticker, loadings in EXTRA_LOADINGS.items():
        planted = sum(size * moves[yardstick] for yardstick, size in loadings.items())
        moves[ticker] = planted + rng.normal(0, 0.008, n_days)
    del moves[BENCHMARK]
    frames = {t: _bars(rng, close.index, t, r, 1e6) for t, r in moves.items()}
    frames["SYN_USDCAD"][["open", "high", "low", "close"]] /= 75  # near a real exchange rate
    frames["SYN_NEW"] = frames["SYN_NEW"].tail(NEW_DAYS)
    return pd.concat(frames.values()).sort_index()


def make_headlines(tickers: list[str], asof: pd.Timestamp, seed: int = 0) -> pd.DataFrame:
    """0 to 6 clearly labelled fake headlines per ticker, from the 10 days before `asof`."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp(asof)
    end = end.tz_localize("UTC") if end.tz is None else end.tz_convert("UTC")
    rows = []
    for ticker in tickers:
        for i in range(rng.integers(0, 7)):
            rows.append(
                {
                    "ticker": ticker,
                    "published": end - pd.Timedelta(seconds=int(rng.integers(1, 10 * 86400))),
                    "title": "[SYNTHETIC] " + str(rng.choice(TEMPLATES)).format(ticker),
                    "publisher": "synthetic",
                    "url": f"https://example.com/synthetic/{seed}/{ticker}/{i}",
                }
            )
    out = pd.DataFrame(rows, columns=["ticker", "published", "title", "publisher", "url"])
    out["published"] = pd.to_datetime(out["published"], utc=True).dt.as_unit("ns")
    return out


def make_accounts() -> Accounts:
    """Four fiscal years of an invented company with 2% growth, a 16% margin and no debt."""
    ends = pd.DatetimeIndex([f"{year}-12-31" for year in range(2022, 2026)], name="year_end")
    sales = 100e6 / 1.02 ** np.arange(3, -1, -1)
    profit, depreciation = 0.16 * sales, 0.04 * sales
    net_income = 0.75 * profit
    years = pd.DataFrame(
        {
            "sales": sales,
            "operating_profit": profit,
            "pretax": profit,
            "tax": 0.25 * profit,
            "interest": 0.0,
            "net_income": net_income,
            "depreciation": depreciation,
            "operating_cash": net_income + depreciation,
            "capital_spending": depreciation,
            "stock_pay": 0.01 * sales,
            "dividends": 0.06 * sales,
            "cash": 0.0,
            "debt": 0.0,
            "leases": 0.0,
            "debt_due": 0.0,
            "equity": 0.8 * sales,
            "outside_owners": 0.0,
            "preferred": 0.0,
        },
        index=ends,
    )
    return Accounts("Example company (invented)", "Example", "Example", "USD", 10e6, years)
