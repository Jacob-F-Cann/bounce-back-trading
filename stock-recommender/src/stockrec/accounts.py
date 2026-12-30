"""A company's yearly accounts: fetching them, measures of quality, and the valuation's start."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from stockrec.valuation import Company, Drivers

# Our column -> (Yahoo statement, Yahoo row). Outflows are stored as positive amounts.
ROWS = {
    "sales": ("income_stmt", "Total Revenue"),
    "operating_profit": ("income_stmt", "Operating Income"),
    "pretax": ("income_stmt", "Pretax Income"),
    "tax": ("income_stmt", "Tax Provision"),
    "interest": ("income_stmt", "Interest Expense"),
    "net_income": ("income_stmt", "Net Income Common Stockholders"),
    "depreciation": ("income_stmt", "Reconciled Depreciation"),
    "operating_cash": ("cashflow", "Operating Cash Flow"),
    "capital_spending": ("cashflow", "Capital Expenditure"),
    "stock_pay": ("cashflow", "Stock Based Compensation"),
    "dividends": ("cashflow", "Common Stock Dividend Paid"),
    "cash": ("balance_sheet", "Cash Cash Equivalents And Short Term Investments"),
    "debt": ("balance_sheet", "Total Debt"),
    "debt_due": ("balance_sheet", "Current Debt And Capital Lease Obligation"),
    "equity": ("balance_sheet", "Stockholders Equity"),
    "outside_owners": ("balance_sheet", "Minority Interest"),
    "preferred": ("balance_sheet", "Preferred Stock"),
}
# One figure from each statement. Yahoo lists a new year with its sales alone at first.
COMPLETE_YEAR = ["sales", "operating_cash", "equity"]
NEGATIVE_IN_SOURCE = ["capital_spending", "dividends"]
# These need models of capital or property cash flow, which are not built here.
UNSUITED_SECTORS = ["Financial Services", "Real Estate", "Utilities"]
UNSUITED_INDUSTRIES = ["Oil & Gas Midstream"]

HIGHEST_TAX = 0.35
US_TAX = 0.21  # used only when no profitable year shows a rate
LEAST_CAPITAL_CHANGE = 0.05  # a smaller change makes the return on new capital meaningless
GROWTH_LIMITS = (-0.05, 0.15)  # past growth outside these is not assumed to go on
LONG_RUN_GROWTH = 0.025
RETURN_ON_NEW = 0.15
COST_OF_EQUITY = 0.085


@dataclass(frozen=True)
class Accounts:
    name: str
    sector: str
    industry: str
    currency: str
    shares: float  # today, all classes
    years: pd.DataFrame  # ROWS as columns, indexed by the last day of each fiscal year


def fetch_accounts(ticker: str) -> Accounts:
    """Up to four complete fiscal years from Yahoo Finance. ValueError if there are none."""
    import yfinance as yf

    source = yf.Ticker(ticker)
    statements = {name: getattr(source, name) for name in ("income_stmt", "cashflow")}
    statements["balance_sheet"] = source.balance_sheet
    columns = {
        ours: statements[name].loc[row]
        for ours, (name, row) in ROWS.items()
        if row in statements[name].index
    }
    years = pd.DataFrame(columns).reindex(columns=list(ROWS)).astype("float64").sort_index()
    years = years.dropna(subset=COMPLETE_YEAR)
    if years.empty:
        raise ValueError("Yahoo has no complete yearly accounts for it")
    years[NEGATIVE_IN_SOURCE] *= -1
    years.index = pd.DatetimeIndex(years.index, name="year_end")
    info = source.info
    return Accounts(
        name=info.get("longName") or ticker,
        sector=info.get("sector") or "",
        industry=info.get("industry") or "",
        currency=info.get("financialCurrency") or "",
        shares=float(info.get("impliedSharesOutstanding") or np.nan),
        years=years,
    )


def _tax_rate(years: pd.DataFrame) -> float:
    """The median rate of the profitable years, within sensible limits."""
    rates = (years["tax"] / years["pretax"])[years["pretax"] > 0].dropna()
    return float(rates.median().clip(0, HIGHEST_TAX)) if len(rates) else US_TAX


def quality(years: pd.DataFrame) -> pd.DataFrame:
    """Cash, returns and debt measures for each fiscal year. NaN where a figure is missing."""
    after_tax = years["operating_profit"] * (1 - _tax_rate(years))
    equity = years["equity"] + years["outside_owners"].fillna(0)
    capital = equity + years["debt"] - years["cash"]
    average = capital.rolling(2).mean()
    change = capital.diff()
    meaningful = change.abs() >= LEAST_CAPITAL_CHANGE * capital.shift().abs()
    free_cash = years["operating_cash"] - years["capital_spending"]
    ebitda = years["operating_profit"] + years["depreciation"]
    return pd.DataFrame(
        {
            "sales": years["sales"],
            "margin": years["operating_profit"] / years["sales"],
            "free_cash": free_cash,
            "owner_earnings": free_cash - years["stock_pay"],
            "cash_conversion": (years["operating_cash"] / years["net_income"]).where(
                years["net_income"] > 0
            ),
            "return_on_capital": (after_tax / average).where(average > 0),
            "return_on_new_capital": (after_tax.diff() / change).where(meaningful & (change > 0)),
            "net_debt_to_ebitda": ((years["debt"] - years["cash"]) / ebitda).where(ebitda > 0),
            "interest_cover": (years["operating_profit"] / years["interest"]).where(
                years["interest"] > 0
            ),
        }
    )


def _interest(years: pd.DataFrame) -> tuple[float, str | None]:
    """Last year's interest, or an estimate from the latest known rate and a note saying so."""
    last = years.iloc[-1]
    if pd.notna(last["interest"]):
        return float(last["interest"]), None
    if not last["debt"] > 0:
        return 0.0, None
    rates = (years["interest"] / years["debt"].where(years["debt"] > 0)).dropna()
    if rates.empty:
        raise ValueError("it has debt, but Yahoo gives no interest cost")
    note = f"Interest is not reported, so it is estimated from the {rates.index[-1]:%Y} rate."
    return float(rates.iloc[-1] * last["debt"]), note


def starting_point(accounts: Accounts) -> tuple[Company, list[str]]:
    """Where the forecast starts, and what was estimated. ValueError says why there is none."""
    if accounts.sector in UNSUITED_SECTORS or accounts.industry in UNSUITED_INDUSTRIES:
        kind = accounts.industry or accounts.sector
        raise ValueError(f"this general model does not suit its industry ({kind})")
    if accounts.currency != "USD":
        raise ValueError("its accounts are not in US dollars")
    if not accounts.shares > 0:
        raise ValueError("its number of shares is missing")
    last = accounts.years.iloc[-1]
    needed = ["operating_profit", "depreciation", "cash", "debt"]
    if missing := [name.replace("_", " ") for name in needed if pd.isna(last[name])]:
        raise ValueError(f"Yahoo gives no figure for {', '.join(missing)}")
    if last["operating_profit"] <= 0:
        raise ValueError("it made no operating profit last year")
    interest, note = _interest(accounts.years)
    optional = last[["dividends", "outside_owners", "preferred"]].fillna(0)
    company = Company(
        sales=last["sales"],
        margin=last["operating_profit"] / last["sales"],
        tax_rate=_tax_rate(accounts.years),
        depreciation=last["depreciation"] / last["sales"],
        shares=accounts.shares,
        dividend=optional["dividends"] / accounts.shares,
        cash=last["cash"],
        debt=last["debt"],
        interest=interest,
        other_claims=optional["outside_owners"] + optional["preferred"],
    )
    return company, [note] if note else []


def past_growth(years: pd.DataFrame) -> float:
    """Average yearly growth of sales over the years held; NaN with only one."""
    sales = years["sales"]
    if len(sales) < 2:
        return np.nan
    return float((sales.iloc[-1] / sales.iloc[0]) ** (1 / (len(sales) - 1)) - 1)


def default_drivers(company: Company, years: pd.DataFrame, price: float) -> Drivers:
    """Assumptions to start from: past growth within limits that fades, and today's margin."""
    growth = past_growth(years)
    early = LONG_RUN_GROWTH if np.isnan(growth) else float(np.clip(growth, *GROWTH_LIMITS))
    ebitda = company.sales * (company.margin + company.depreciation)
    whole = price * company.shares + company.debt + company.other_claims - company.cash
    return Drivers(
        growth_early=early,
        growth_late=(early + LONG_RUN_GROWTH) / 2,
        growth_forever=LONG_RUN_GROWTH,
        margin=company.margin,
        return_on_new=RETURN_ON_NEW,
        cost_of_equity=COST_OF_EQUITY,
        dividend_growth=max(early, 0.0),
        exit_multiple=whole / ebitda,
    )
