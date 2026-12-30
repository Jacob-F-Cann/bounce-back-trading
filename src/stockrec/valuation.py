"""What a share is worth under stated assumptions: a ten-year forecast and its present value.

Every result is arithmetic on the assumptions given to it. Nothing here is fitted or tested, and
nothing here ranks a stock. The general model does not suit banks, insurers, property companies,
pipelines or utilities.
"""

from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq

YEARS = 10
STEP_YEAR = 5  # the margin reaches its target, and the later growth rate starts, after this year
MIN_SPREAD = 0.01  # least gap between the cost of equity and growth forever
GROWTH_SEARCH = np.linspace(-0.30, 0.60, 91)  # where implied_growth looks for answers


@dataclass(frozen=True)
class Company:
    """Where the forecast starts. Money in any one unit, `shares` in the same unit of shares."""

    sales: float
    margin: float  # operating profit / sales
    tax_rate: float
    depreciation: float  # share of sales
    shares: float
    dividend: float = 0.0  # a share, last year
    cash: float = 0.0
    debt: float = 0.0
    interest: float = 0.0  # a year
    other_claims: float = 0.0  # preferred shares and outside owners of subsidiaries


@dataclass(frozen=True)
class Drivers:
    """The assumptions. Rates are fractions a year."""

    growth_early: float  # sales, years 1 to 5
    growth_late: float  # sales, years 6 to 10
    growth_forever: float  # after year 10
    margin: float  # reached in year 5
    return_on_new: float  # after-tax profit on each new dollar invested
    cost_of_equity: float  # the yearly return an owner requires
    dividend_growth: float
    exit_multiple: float  # company value / EBITDA when the shares are sold in year 10

    @property
    def problem(self) -> str | None:
        """Why no value can be given, or None."""
        if self.cost_of_equity - self.growth_forever < MIN_SPREAD - 1e-9:
            return "The cost of equity must be at least 1 point above growth after year 10."
        if self.return_on_new <= max(self.growth_forever, 0):
            return "The return on new investment must be above growth after year 10."
        return None


class Value(NamedTuple):
    """Value of one share and its parts."""

    total: float
    first_years: float  # present value of the cash of years 1 to 10
    later_years: float  # present value of everything after
    cash_and_claims: float  # cash held today less the claims that rank ahead


class Refinanced(NamedTuple):
    interest: float
    coverage: float  # operating profit / interest
    cash_change: float  # a year, after tax


def _reinvested(growth, profit, return_on_new: float):
    """Investment beyond depreciation that the growth needs. Shrinking releases nothing."""
    return np.maximum(growth, 0) * np.maximum(profit, 0) / return_on_new


def forecast(company: Company, drivers: Drivers) -> pd.DataFrame:
    """Sales, profits and owners' cash of years 1 to 10. Debt and its interest stay as they are."""
    year = np.arange(1, YEARS + 1)
    growth = np.where(year <= STEP_YEAR, drivers.growth_early, drivers.growth_late)
    sales = company.sales * np.cumprod(1 + growth)
    margin = company.margin + (drivers.margin - company.margin) * np.minimum(year / STEP_YEAR, 1)
    profit = sales * margin
    after_tax = profit * (1 - company.tax_rate)
    interest = company.interest * (1 - company.tax_rate)
    return pd.DataFrame(
        {
            "sales": sales,
            "operating_profit": profit,
            "ebitda": profit + company.depreciation * sales,
            "after_tax_profit": after_tax,
            "owner_cash": after_tax
            - _reinvested(growth, after_tax, drivers.return_on_new)
            - interest,
            "dividend": company.dividend * (1 + drivers.dividend_growth) ** year,  # a share
        },
        index=pd.Index(year, name="year"),
    )


def share_value(company: Company, drivers: Drivers) -> Value:
    """Discounted cash flow to owners, if all spare cash is paid out. NaN if `problem` is set."""
    if drivers.problem:
        return Value(*[np.nan] * 4)
    years = forecast(company, drivers)
    k, g = drivers.cost_of_equity, drivers.growth_forever
    discount = (1 + k) ** -years.index.to_numpy(dtype="float64")
    first = float((years["owner_cash"] * discount).sum())

    next_profit = years["after_tax_profit"].iloc[-1] * (1 + g)
    operations = (next_profit - _reinvested(g, next_profit, drivers.return_on_new)) / (k - g)
    interest = company.interest * (1 - company.tax_rate) / k  # the same amount every year
    later = float((operations - interest) * discount[-1])

    held = company.cash - company.other_claims
    parts = [part / company.shares for part in (first, later, held)]
    return Value(sum(parts), *parts)


def exit_price(company: Company, drivers: Drivers) -> float:
    """Price of a share sold in year 10. Cash not paid as dividends is kept and earns nothing."""
    years = forecast(company, drivers)
    kept = years["owner_cash"].sum() - years["dividend"].sum() * company.shares
    held = company.cash + kept - company.debt - company.other_claims
    return max(drivers.exit_multiple * years["ebitda"].iloc[-1] + held, 0.0) / company.shares


def shareholder_return(company: Company, drivers: Drivers, price: float) -> float:
    """Yearly return from buying at `price`, taking the dividends and selling in year 10."""
    paid = forecast(company, drivers)["dividend"].to_numpy(copy=True)
    paid[-1] += exit_price(company, drivers)
    years = np.arange(1, YEARS + 1)

    def gain(rate: float) -> float:
        return float((paid / (1 + rate) ** years).sum()) - price

    low, high = -0.95, 10.0
    return brentq(gain, low, high) if gain(low) > 0 > gain(high) else np.nan


def _value_at(growth: float, company: Company, drivers: Drivers) -> float:
    """Value of a share if sales grow at one rate for all ten years."""
    steady = replace(drivers, growth_early=growth, growth_late=growth)
    return share_value(company, steady).total


def value_by_growth(company: Company, drivers: Drivers) -> pd.Series:
    """Value of a share for each growth rate in GROWTH_SEARCH."""
    values = [_value_at(growth, company, drivers) for growth in GROWTH_SEARCH]
    return pd.Series(values, index=pd.Index(GROWTH_SEARCH, name="growth"), name="value")


def implied_growth(company: Company, drivers: Drivers, price: float) -> list[float]:
    """Each steady sales growth for years 1 to 10 at which a share is worth `price`.

    Usually one. None if no growth searched gives the price; several if more than one does.
    """

    def gap(growth: float) -> float:
        return _value_at(growth, company, drivers) - price

    above = (value_by_growth(company, drivers) > price).to_numpy()
    crossings = np.flatnonzero(above[1:] != above[:-1])
    return [brentq(gap, GROWTH_SEARCH[i], GROWTH_SEARCH[i + 1]) for i in crossings]


def scenarios(base: Drivers) -> dict[str, Drivers]:
    """A weaker and a stronger version of the same assumptions. They carry no probabilities."""
    bear = replace(
        base,
        growth_early=base.growth_early - 0.04,
        growth_late=base.growth_late - 0.04,
        growth_forever=base.growth_forever - 0.04,
        margin=base.margin * 11 / 16,
        dividend_growth=base.dividend_growth - 0.04,
        exit_multiple=base.exit_multiple * 0.75,
    )
    bull = replace(
        base,
        growth_early=base.growth_early + 0.04,
        growth_late=base.growth_late + 0.0225,
        growth_forever=base.growth_forever + 0.005,
        margin=base.margin * 19 / 16,
        dividend_growth=base.dividend_growth + 0.02,
        exit_multiple=base.exit_multiple * 1.1,
    )
    return {"Bear": bear, "Base": base, "Bull": bull}


def sensitivity(
    company: Company, drivers: Drivers, costs: list[float], growths: list[float]
) -> pd.DataFrame:
    """Value of a share for each cost of equity (rows) and growth after year 10 (columns)."""
    values = [
        [
            share_value(company, replace(drivers, cost_of_equity=k, growth_forever=g)).total
            for g in growths
        ]
        for k in costs
    ]
    index = pd.Index(costs, name="cost_of_equity")
    return pd.DataFrame(values, index=index, columns=pd.Index(growths, name="growth_forever"))


def refinance(
    debt: float, rate: float, profit: float, tax_rate: float, amount: float, new_rate: float
) -> Refinanced:
    """Yearly interest, and its cover, once `amount` of the debt costs `new_rate`."""
    extra = amount * (new_rate - rate)
    interest = debt * rate + extra
    coverage = profit / interest if interest > 0 else np.nan
    return Refinanced(interest, coverage, -extra * (1 - tax_rate))
