from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stockrec import accounts
from stockrec.synthetic import EXAMPLE_PRICE, make_accounts

EXAMPLE = make_accounts()


def changed(column, value, year=-1):
    """The example accounts with one figure of one year replaced."""
    years = EXAMPLE.years.copy()
    years.iloc[year, years.columns.get_loc(column)] = value
    return replace(EXAMPLE, years=years)


def test_quality_of_the_example():
    last = accounts.quality(EXAMPLE.years).iloc[-1]
    assert last["free_cash"] == pytest.approx(12e6)
    assert last["owner_earnings"] == pytest.approx(11e6)
    capital = 0.8 * (100e6 + 100e6 / 1.02) / 2
    assert last["return_on_capital"] == pytest.approx(12e6 / capital)
    assert np.isnan(last["return_on_new_capital"])  # capital rose by only 2%
    assert np.isnan(last["interest_cover"])  # there is no interest to cover


def test_return_on_new_capital():
    grown = changed("equity", 1.5 * EXAMPLE.years["equity"].iloc[-2])
    measured = accounts.quality(grown.years)["return_on_new_capital"].iloc[-1]
    sales = EXAMPLE.years["sales"]
    added = 0.5 * EXAMPLE.years["equity"].iloc[-2]
    assert measured == pytest.approx(0.12 * (sales.iloc[-1] - sales.iloc[-2]) / added)


def test_starting_point_reads_the_last_year():
    company, notes = accounts.starting_point(EXAMPLE)
    assert company.margin == pytest.approx(0.16) and company.tax_rate == pytest.approx(0.25)
    assert company.dividend == pytest.approx(0.60) and notes == []


@pytest.mark.parametrize(
    "held, reason",
    [
        (replace(EXAMPLE, sector="Real Estate"), "does not suit"),
        (replace(EXAMPLE, industry="Oil & Gas Midstream"), "does not suit"),
        (replace(EXAMPLE, currency="EUR"), "not in US dollars"),
        (replace(EXAMPLE, shares=np.nan), "missing"),
        (changed("cash", np.nan), "no figure for cash"),
        (changed("operating_profit", -1.0), "no operating profit"),
        (changed("debt", 5e6), None),
    ],
)
def test_companies_without_a_value(held, reason):
    if reason is None:
        accounts.starting_point(held)
        return
    with pytest.raises(ValueError, match=reason):
        accounts.starting_point(held)


def test_missing_interest_is_estimated_and_reported():
    years = changed("interest", np.nan).years
    years["debt"] = 50e6
    years.iloc[-2, years.columns.get_loc("interest")] = 2e6
    company, notes = accounts.starting_point(replace(EXAMPLE, years=years))
    assert company.interest == pytest.approx(2e6) and "estimated from the 2024 rate" in notes[0]
    years["interest"] = np.nan
    with pytest.raises(ValueError, match="no interest cost"):
        accounts.starting_point(replace(EXAMPLE, years=years))


def test_default_assumptions_stay_within_limits():
    fast = EXAMPLE.years.assign(sales=[1e6, 1e7, 5e7, 1e8])
    company, _ = accounts.starting_point(EXAMPLE)
    drivers = accounts.default_drivers(company, fast, EXAMPLE_PRICE)
    assert drivers.growth_early == 0.15 and drivers.growth_late == pytest.approx(0.0875)
    assert drivers.exit_multiple == pytest.approx(7.5) and drivers.problem is None
    assert np.isnan(accounts.past_growth(fast.tail(1)))


def test_fetch_turns_statements_into_years(monkeypatch):
    ends = pd.to_datetime(["2025-12-31", "2024-12-31", "2023-12-31"])

    class Source:
        def __init__(self, ticker):
            self.income_stmt = pd.DataFrame([[3.0, 2.0, 1.0]], ["Total Revenue"], ends)
            rows = ["Operating Cash Flow", "Capital Expenditure"]
            self.cashflow = pd.DataFrame([[None, 5.0, 4.0], [None, -2.0, -1.0]], rows, ends)
            self.balance_sheet = pd.DataFrame([[9.0, 8.0]], ["Stockholders Equity"], ends[1:])
            self.info = {"longName": "A", "financialCurrency": "USD"}
            if ticker == "FUND":
                self.income_stmt = pd.DataFrame()

    monkeypatch.setattr("yfinance.Ticker", Source)
    held = accounts.fetch_accounts("A")
    assert held.years["sales"].tolist() == [1.0, 2.0]  # oldest first; 2025 is incomplete
    assert held.years["capital_spending"].tolist() == [1.0, 2.0]
    assert held.years["debt"].isna().all() and np.isnan(held.shares)
    with pytest.raises(ValueError, match="no complete yearly accounts"):
        accounts.fetch_accounts("FUND")
