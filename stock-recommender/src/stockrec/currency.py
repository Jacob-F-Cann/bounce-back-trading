"""Prices of US and Canadian listings in one currency. Display only."""

import pandas as pd

CANADIAN = (".TO", ".V", ".NE", ".CN", "-CAD")
US_INDEXES = {"^DJI", "^GSPC", "^IXIC", "^NDX", "^RUT"}


def listed_in(ticker: str) -> str | None:
    """The currency of a Yahoo symbol: CAD, USD, or None if the symbol does not show it."""
    if ticker.endswith(CANADIAN):
        return "CAD"
    foreign = "." in ticker or ticker.endswith("=X")
    if foreign or (ticker.startswith("^") and ticker not in US_INDEXES):
        return None
    return "USD"


def in_canadian_dollars(close: pd.DataFrame, rate: pd.Series) -> pd.DataFrame:
    """`close` in Canadian dollars. `rate` is the price of one US dollar, on the same dates.

    The rate's own column is already in Canadian dollars. Names in an unknown currency are left
    out, and US prices are missing where the rate is.
    """
    out = {}
    for ticker, prices in close.items():
        if ticker == rate.name or listed_in(ticker) == "CAD":
            out[ticker] = prices
        elif listed_in(ticker) == "USD":
            out[ticker] = prices * rate
    return pd.DataFrame(out, index=close.index)


def last_in_us_dollars(prices: pd.Series, rate: pd.Series) -> float:
    """The last price of the listing `prices` is named after, in US dollars.

    `rate` is the price of one US dollar in Canadian dollars, used for Canadian listings.
    ValueError if the currency is unknown or there is no exchange rate.
    """
    known = prices.dropna()
    listing = listed_in(str(prices.name))
    if listing == "USD":
        return float(known.iloc[-1])
    rate = rate[: known.index[-1]].dropna()
    if listing != "CAD" or rate.empty:
        raise ValueError("its price could not be put into US dollars")
    return float(known.iloc[-1] / rate.iloc[-1])
