"""SEC filings against Yahoo's accounts, on the invented company of make_accounts."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stockrec import sec, sec_accounts
from stockrec.synthetic import make_accounts

EXAMPLE = make_accounts()
NAMES = {  # the label the invented company files each figure under
    "sales": "Revenues",
    "operating_profit": "OperatingIncomeLoss",
    "operating_cash": "NetCashProvidedByUsedInOperatingActivities",
    "depreciation": "DepreciationDepletionAndAmortization",
    "interest": "InterestExpense",
    "cash": "CashCashEquivalentsAndShortTermInvestments",
    "equity": "StockholdersEquity",
    "debt": "LongTermDebt",
}


def filed(end, figures, months=12, form="10-K"):
    """Rows of (label, fact) for one report, as the SEC lists them."""
    end = pd.Timestamp(end)
    start = end - pd.DateOffset(months=months) + pd.Timedelta(days=1)
    for column, value in figures.items():
        fact = {"end": f"{end:%Y-%m-%d}", "val": value, "form": form, "filed": f"{end:%Y-%m-%d}"}
        if column in sec_accounts.FLOWS:
            fact["start"] = f"{start:%Y-%m-%d}"
        yield NAMES[column], fact


def document(*reports):
    facts = {}
    for report in reports:
        for label, fact in report:
            facts.setdefault(label, {"units": {"USD": []}})["units"]["USD"].append(fact)
    return {"facts": {"us-gaap": facts}}


def yearly(year, **changes):
    row = EXAMPLE.years.loc[f"{year}-12-31", list(NAMES)].to_dict()
    return filed(f"{year}-12-31", row | changes)


def missing(column, year=2025):
    years = EXAMPLE.years.copy()
    years.loc[f"{year}-12-31", column] = np.nan
    return replace(EXAMPLE, years=years)


def test_blanks_are_filled_and_yahoo_keeps_what_it_has():
    filings = sec_accounts.parse_filings(document(yearly(2024), yearly(2025, interest=3e6)))
    held = sec_accounts.add_filings(missing("operating_profit"), filings)
    assert held.latest["operating_profit"] == pytest.approx(16e6)
    assert held.source("operating_profit") == "SEC" and held.source("sales") == "Yahoo"
    assert held.latest["interest"] == 0.0


def test_a_label_that_disagrees_with_yahoo_is_not_trusted():
    reports = [yearly(year, operating_profit=8e6) for year in (2024, 2025)]
    filings = sec_accounts.parse_filings(document(*reports))
    held = sec_accounts.add_filings(missing("operating_profit"), filings)
    assert np.isnan(held.latest["operating_profit"])


def test_the_latest_four_quarters_come_from_year_to_date_figures():
    def half(year, sales):
        figures = {"sales": sales, "operating_cash": 8e6, "operating_profit": 8e6}
        return filed(f"{year}-06-30", figures | {"depreciation": 2e6}, 6, "10-Q")

    balance = filed("2026-06-30", {"cash": 7e6, "equity": 90e6, "debt": 0.0}, form="10-Q")
    reports = [yearly(2025), half(2025, 45e6), half(2026, 65e6), balance]
    held = sec_accounts.add_filings(EXAMPLE, sec_accounts.parse_filings(document(*reports)))
    assert held.latest.name == pd.Timestamp("2026-06-30")
    assert held.latest["sales"] == pytest.approx(100e6 + 65e6 - 45e6)
    assert held.latest["cash"] == 7e6 and held.source("cash") == "SEC"
    # Without last year's first half there is no way to work the figure out.
    held = sec_accounts.add_filings(
        EXAMPLE, sec_accounts.parse_filings(document(yearly(2025), half(2026, 65e6)))
    )
    assert "sales" not in held.recent or held.recent["sales"].isna().all()


def test_a_new_year_and_company_dates_a_few_days_off():
    new = filed("2027-01-02", {"sales": 110e6, "operating_cash": 17e6, "equity": 90e6})
    filings = sec_accounts.parse_filings(document(yearly(2025), new))
    held = sec_accounts.add_filings(EXAMPLE, filings)
    assert held.years["sales"].iloc[-1] == 110e6 and len(held.years) == 5
    yahoo = replace(EXAMPLE, years=EXAMPLE.years.rename(index=lambda day: day - pd.Timedelta("3D")))
    assert len(sec_accounts.add_filings(yahoo, filings).years) == 5  # 2025 is not doubled


def test_no_debt_is_assumed_only_for_a_company_that_never_borrowed():
    reports = [yearly(2024), yearly(2025)]
    unlabelled = [[row for row in report if row[0] != "LongTermDebt"] for report in reports]
    filings = sec_accounts.parse_filings(document(*unlabelled))
    assert sec_accounts.add_filings(missing("debt"), filings).latest["debt"] == 0.0
    held = missing("debt")
    held.years.iloc[0, held.years.columns.get_loc("debt")] = 50e6
    assert np.isnan(sec_accounts.add_filings(held, filings).latest["debt"])


def test_differences_above_two_percent_are_listed():
    report = yearly(2025, operating_profit=12e6, sales=101e6)
    year, table = sec_accounts.differences(EXAMPLE, sec_accounts.parse_filings(document(report)))
    assert year == pd.Timestamp("2025-12-31") and table.index.tolist() == ["operating_profit"]
    assert table.loc["operating_profit", "gap"] == pytest.approx(-0.25)


def test_yahoo_is_used_alone_when_the_sec_fails(monkeypatch):
    def fail(path):
        raise OSError("HTTP 503")

    monkeypatch.setattr(sec_accounts, "fetch_accounts", lambda ticker: EXAMPLE)
    monkeypatch.setattr(sec, "get_json", fail)
    for cik in (1, None):
        checked = sec_accounts.fetch_checked_accounts("A", cik)
        assert checked.compared is None and checked.differences.empty
        assert checked.accounts.years.equals(EXAMPLE.years)


def under(label, rows):
    """The same facts filed under another label."""
    return [(label, fact) for _, fact in rows]


def test_restructuring_is_added_back_as_yahoo_leaves_it_out():
    reports = []
    for year in (2024, 2025):
        profit = EXAMPLE.years.loc[f"{year}-12-31", "operating_profit"]
        charge = filed(f"{year}-12-31", {"operating_profit": 0.3 * profit})
        reports += [yearly(year, operating_profit=0.7 * profit)]
        reports += [under("RestructuringCharges", charge)]
    filings = sec_accounts.parse_filings(document(*reports))
    held = sec_accounts.add_filings(missing("operating_profit"), filings)
    assert held.latest["operating_profit"] == pytest.approx(16e6)


def test_debt_that_moves_to_a_new_label_still_counts():
    """The loan is long-term in the year compared with Yahoo, and partly due soon in the next."""
    yahoo = missing("debt")
    yahoo.years.loc["2024-12-31", "debt"] = 50e6
    filings = sec_accounts.parse_filings(
        document(
            [row for row in yearly(2024) if row[0] != "LongTermDebt"],
            [row for row in yearly(2025) if row[0] != "LongTermDebt"],
            under("LongTermDebtNoncurrent", filed("2024-12-31", {"debt": 50e6})),
            under("LongTermDebtNoncurrent", filed("2025-12-31", {"debt": 30e6})),
            under("DebtCurrent", filed("2025-12-31", {"debt": 20e6})),
        )
    )
    assert sec_accounts.add_filings(yahoo, filings).latest["debt"] == 50e6
