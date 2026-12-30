"""A company's yearly accounts: fetching them, measures of quality, and the valuation's start."""

from dataclasses import dataclass, field, replace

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
    "leases": ("balance_sheet", "Capital Lease Obligations"),  # part of debt
    "debt_due": ("balance_sheet", "Current Debt And Capital Lease Obligation"),
    "equity": ("balance_sheet", "Stockholders Equity"),
    "outside_owners": ("balance_sheet", "Minority Interest"),
    "preferred": ("balance_sheet", "Preferred Stock"),
}
# One figure from each statement. Yahoo lists a new year with its sales alone at first.
COMPLETE_YEAR = ["sales", "operating_cash", "equity"]
NEGATIVE_IN_SOURCE = ["capital_spending", "dividends"]
# A later period than the last year is used only with these too: the forecast starts from them.
STARTING_FIGURES = [*COMPLETE_YEAR, "operating_profit", "depreciation", "cash", "debt"]
LATEST = {  # Yahoo's statements for the latest four quarters, and the balance sheet that ends them
    "income_stmt": "ttm_income_stmt",
    "cashflow": "ttm_cashflow",
    "balance_sheet": "quarterly_balance_sheet",
}
SAME_DATE = pd.Timedelta(days=10)  # Yahoo gives month ends, companies often the nearest Saturday
YAHOO, SEC = "Yahoo", "SEC"
# These need models of capital or property cash flow, which are not built here.
UNSUITED_SECTORS = ["Financial Services", "Real Estate", "Utilities"]
UNSUITED_INDUSTRIES = ["Oil & Gas Midstream"]

HIGHEST_TAX = 0.35
US_TAX = 0.21  # used only when no profitable year shows a rate
ONLY_LEASES = 0.99  # share of debt that is leases, above which nothing was borrowed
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
    # The latest four quarters in the same columns; `complete` leaves one row or none.
    recent: pd.DataFrame = field(default_factory=lambda: _no_years())
    from_sec: frozenset[tuple[pd.Timestamp, str]] = frozenset()  # (period end, column)

    @property
    def latest(self) -> pd.Series:
        """The newest 12 months held."""
        return (self.years if self.recent.empty else self.recent).iloc[-1]

    def source(self, column: str) -> str:
        """Where the latest figure in `column` comes from."""
        return SEC if (self.latest.name, column) in self.from_sec else YAHOO


def _no_years() -> pd.DataFrame:
    return pd.DataFrame(columns=list(ROWS), index=pd.DatetimeIndex([]), dtype="float64")


def _in_our_columns(statements: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Yahoo's three statements as ROWS by period end, oldest first."""
    columns = {
        ours: statements[name].loc[row]
        for ours, (name, row) in ROWS.items()
        if row in statements[name].index
    }
    table = pd.DataFrame(columns).reindex(columns=list(ROWS)).astype("float64").sort_index()
    table[NEGATIVE_IN_SOURCE] *= -1
    table.index = pd.DatetimeIndex(table.index, name="year_end")
    return table


def fetch_accounts(ticker: str) -> Accounts:
    """Up to five fiscal years and the latest four quarters from Yahoo Finance, with gaps."""
    import yfinance as yf

    source = yf.Ticker(ticker)
    years = _in_our_columns({name: getattr(source, name) for name in LATEST})
    if years.empty:
        raise ValueError("Yahoo has no yearly accounts for it (funds and indexes have none)")
    recent = _in_our_columns({name: getattr(source, latest) for name, latest in LATEST.items()})
    info = source.info
    return Accounts(
        name=info.get("longName") or ticker,
        sector=info.get("sector") or "",
        industry=info.get("industry") or "",
        currency=info.get("financialCurrency") or "",
        shares=float(info.get("impliedSharesOutstanding") or np.nan),
        years=years,
        recent=recent,
    )


def complete(held: Accounts) -> Accounts:
    """The accounts without incomplete periods. ValueError if no year is complete.

    A newer year or quarter is kept only if the forecast can start from it.
    """
    years = held.years.dropna(subset=COMPLETE_YEAR)
    if years.empty:
        raise ValueError("no complete yearly accounts were found")
    usable = years.dropna(subset=STARTING_FIGURES).index
    if len(usable):
        years = years[years.index <= usable[-1]]
    recent = held.recent.dropna(subset=STARTING_FIGURES).tail(1)
    return replace(held, years=years, recent=recent[recent.index > years.index[-1] + SAME_DATE])


def only_leases(years: pd.DataFrame) -> bool:
    """Whether debt is known for some period and never included borrowed money."""
    known = years[years["debt"].notna()]
    borrowed = known["debt"] > 0
    leased = known["leases"] >= ONLY_LEASES * known["debt"]
    return len(known) > 0 and bool((~borrowed | leased).all())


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


def quality_by_period(accounts: Accounts) -> pd.DataFrame:
    """`quality` for each fiscal year, then for the latest four quarters if they are later."""
    measures = quality(accounts.years)
    if accounts.recent.empty:
        return measures
    latest = quality(pd.concat([accounts.years, accounts.recent])).tail(1)
    # Under a year of new capital against up to a year of new profit would mislead.
    return pd.concat([measures, latest.assign(return_on_new_capital=np.nan)])


def _interest(years: pd.DataFrame) -> tuple[float, str | None]:
    """The last period's interest, or an estimate and a note that says how it was made."""
    last = years.iloc[-1]
    if pd.notna(last["interest"]):
        return float(last["interest"]), None
    if not last["debt"] > 0:
        return 0.0, None
    if only_leases(years.tail(1)):
        return 0.0, "Its only debt is leases. Their cost is already in operating profit."
    rates = (years["interest"] / years["debt"].where(years["debt"] > 0)).dropna()
    if rates.empty:
        raise ValueError("it has debt, but no interest cost was found")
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
    last = accounts.latest
    needed = ["operating_profit", "depreciation", "cash", "debt"]
    if missing := [name.replace("_", " ") for name in needed if pd.isna(last[name])]:
        raise ValueError(f"no figure was found for {', '.join(missing)}")
    if last["operating_profit"] <= 0:
        raise ValueError("it made no operating profit in the latest 12 months")
    interest, note = _interest(pd.concat([accounts.years, accounts.recent]))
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
