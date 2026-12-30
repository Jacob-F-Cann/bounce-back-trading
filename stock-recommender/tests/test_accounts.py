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
        (changed("cash", np.nan), "no figure was found for cash"),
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
    quarter = pd.Timestamp("2026-03-31")

    class Source:
        def __init__(self, ticker):
            for latest in accounts.LATEST.values():
                setattr(self, latest, pd.DataFrame())
            self.income_stmt = pd.DataFrame([[3.0, 2.0, 1.0]], ["Total Revenue"], ends)
            rows = ["Operating Cash Flow", "Capital Expenditure"]
            self.cashflow = pd.DataFrame([[None, 5.0, 4.0], [None, -2.0, -1.0]], rows, ends)
            self.balance_sheet = pd.DataFrame([[9.0, 8.0]], ["Stockholders Equity"], ends[1:])
            self.info = {"longName": "A", "financialCurrency": "USD"}
            self.ttm_income_stmt = pd.DataFrame([[4.0]], ["Total Revenue"], [quarter])
            if ticker == "FUND":
                self.income_stmt = self.cashflow = self.balance_sheet = pd.DataFrame()

    monkeypatch.setattr("yfinance.Ticker", Source)
    held = accounts.fetch_accounts("A")
    assert held.years["sales"].tolist() == [1.0, 2.0, 3.0]  # oldest first
    assert held.years["capital_spending"].tolist()[:2] == [1.0, 2.0]
    assert held.recent["sales"].to_dict() == {quarter: 4.0}
    kept = accounts.complete(held)
    assert len(kept.years) == 2 and kept.recent.empty  # 2025 and the quarters are incomplete
    assert held.years["debt"].isna().all() and np.isnan(held.shares)
    with pytest.raises(ValueError, match="no yearly accounts"):
        accounts.fetch_accounts("FUND")


def later_quarters(**changes):
    """The example with four quarters to 30 June 2026 on top of its years."""
    recent = EXAMPLE.years.tail(1).assign(**changes)
    recent.index = pd.DatetimeIndex(["2026-06-30"], name="year_end")
    return replace(EXAMPLE, recent=recent)


def test_the_latest_four_quarters_are_the_starting_point():
    held = accounts.complete(later_quarters(sales=120e6))
    company, _ = accounts.starting_point(held)
    assert company.sales == 120e6 and accounts.past_growth(held.years) == pytest.approx(0.02)
    measured = accounts.quality_by_period(held)
    assert len(measured) == 5 and measured["sales"].iloc[-1] == 120e6


def test_a_newer_period_without_every_starting_figure_is_not_used():
    assert accounts.complete(later_quarters(debt=np.nan)).recent.empty
    held = accounts.complete(changed("operating_profit", np.nan))
    assert held.latest.name == pd.Timestamp("2024-12-31")
    with pytest.raises(ValueError, match="no complete yearly accounts"):
        accounts.complete(replace(EXAMPLE, years=EXAMPLE.years.assign(equity=np.nan)))


def test_debt_that_is_only_leases_has_no_separate_interest():
    years = changed("interest", np.nan).years.assign(debt=5e6, leases=5e6)
    company, notes = accounts.starting_point(replace(EXAMPLE, years=years))
    assert company.interest == 0 and "leases" in notes[0]
    assert accounts.only_leases(years) and not accounts.only_leases(years.assign(debt=np.nan))
    assert not accounts.only_leases(years.assign(debt=[5e6, 9e6, 5e6, 5e6]))
