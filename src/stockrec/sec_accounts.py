"""Accounts from SEC filings, used to fill the gaps in Yahoo's.

Companies label the same item differently, and a label can cover only part of it. So a label is
trusted only if it agrees with Yahoo in the latest year that both have.
"""

import logging
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from itertools import product
from typing import NamedTuple

import numpy as np
import pandas as pd

from stockrec import sec
from stockrec.accounts import (
    COMPLETE_YEAR,
    SAME_DATE,
    SEC,
    YAHOO,
    Accounts,
    complete,
    fetch_accounts,
    only_leases,
)

log = logging.getLogger(__name__)

TRUSTED = 0.10  # an SEC label further than this from Yahoo is not used
DIFFERENT = 0.02  # a smaller difference is not worth showing
YEAR = pd.Timedelta(days=365)

type Labels = tuple[str, ...]  # labels to add up; those a company does not use count as zero
type Period = tuple[pd.Timestamp | None, pd.Timestamp]  # start (None for a balance) and end

_CASH = "CashAndCashEquivalentsAtCarryingValue"
_CONTINUING_CASH = "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"
_BEFORE_TAX = "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"


def _operating_profit_labels() -> list[Labels]:
    """As reported, or before restructuring and write-downs, which Yahoo leaves out."""
    profit = "OperatingIncomeLoss"
    restructuring = [
        (),
        ("RestructuringCharges",),
        ("RestructuringSettlementAndImpairmentProvisions",),
        ("RestructuringCostsAndAssetImpairmentCharges",),
    ]
    written_down = [
        (),
        ("GoodwillImpairmentLoss",),
        ("GoodwillAndIntangibleAssetImpairment",),
        ("AssetImpairmentCharges",),
    ]
    return [(profit, *first, *more) for first, more in product(restructuring, written_down)]


FLOWS: dict[str, list[Labels]] = {
    "sales": [
        ("Revenues",),
        ("RevenueFromContractWithCustomerExcludingAssessedTax",),
        ("RevenueFromContractWithCustomerIncludingAssessedTax",),
        ("SalesRevenueNet",),
    ],
    "operating_profit": _operating_profit_labels(),
    "pretax": [
        (f"{_BEFORE_TAX}ExtraordinaryItemsNoncontrollingInterest",),
        (f"{_BEFORE_TAX}MinorityInterestAndIncomeLossFromEquityMethodInvestments",),
    ],
    "tax": [("IncomeTaxExpenseBenefit",)],
    "interest": [
        ("InterestExpense",),
        ("InterestExpenseNonoperating",),
        ("InterestAndDebtExpense",),
        ("InterestExpenseDebt",),
        ("InterestPaidNet",),  # cash paid, close to the cost
        ("InterestPaid",),
    ],
    "net_income": [
        ("NetIncomeLossAvailableToCommonStockholdersBasic",),
        ("NetIncomeLoss",),
        ("ProfitLoss",),
    ],
    "depreciation": [
        ("DepreciationDepletionAndAmortization",),
        ("DepreciationAmortizationAndAccretionNet",),
        ("DepreciationAndAmortization",),
        ("Depreciation", "AmortizationOfIntangibleAssets"),
        ("DepreciationDepletionAndAmortization", "AmortizationOfIntangibleAssets"),
        ("OtherDepreciationAndAmortization", "AmortizationOfIntangibleAssets"),
        ("Depreciation",),
    ],
    "operating_cash": [
        ("NetCashProvidedByUsedInOperatingActivities",),
        (_CONTINUING_CASH,),
        (_CONTINUING_CASH, "CashProvidedByUsedInOperatingActivitiesDiscontinuedOperations"),
    ],
    "capital_spending": [
        ("PaymentsToAcquirePropertyPlantAndEquipment",),
        ("PaymentsToAcquireProductiveAssets",),
        ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToDevelopSoftware"),
        ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireIntangibleAssets"),
    ],
    "stock_pay": [("ShareBasedCompensation",)],
    "dividends": [("PaymentsOfDividendsCommonStock",), ("PaymentsOfDividends",)],
}


LEASES = ("OperatingLeaseLiabilityNoncurrent", "OperatingLeaseLiabilityCurrent")


def _debt_labels() -> list[Labels]:
    """Long-term debt, debt due within a year and leases, in the ways companies split them."""
    long_term = ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"]
    due = [
        ("DebtCurrent",),
        ("LongTermDebtCurrent", "ShortTermBorrowings"),
        ("LongTermDebtCurrent", "CommercialPaper"),
        ("LongTermDebtAndCapitalLeaseObligationsCurrent", "ShortTermBorrowings"),
        ("LongTermDebtAndCapitalLeaseObligationsCurrent", "CommercialPaper"),
    ]
    finance = ("FinanceLeaseLiabilityNoncurrent", "FinanceLeaseLiabilityCurrent")
    leases = [(*LEASES, *finance), LEASES, LEASES[:1], ()]
    borrowed = [(first, *rest) for first, rest in product(long_term, due)]
    borrowed += [
        ("LongTermDebt",),
        ("LongTermDebt", "CommercialPaper"),
        ("ConvertibleDebtNoncurrent", "ConvertibleDebtCurrent"),
        ("ConvertibleLongTermNotesPayable", "ConvertibleNotesPayableCurrent"),
        ("ShortTermBorrowings",),
    ]
    combined = [(*first, *more) for first, more in product(borrowed, leases)]
    return [*combined, LEASES]  # the last is for a company that has not borrowed


BALANCES: dict[str, list[Labels]] = {
    "cash": [
        ("CashCashEquivalentsAndShortTermInvestments",),
        (_CASH, "ShortTermInvestments"),
        (_CASH, "OtherShortTermInvestments"),
        (_CASH, "MarketableSecuritiesCurrent"),
        (_CASH, "MarketableSecurities"),
        (_CASH, "DebtSecuritiesCurrent"),
        (_CASH, "DebtSecuritiesCurrent", "EquitySecuritiesFvNi"),
        (_CASH, "AvailableForSaleSecuritiesDebtSecuritiesCurrent"),
        (_CASH, "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent"),
    ],
    "debt": _debt_labels(),
    "leases": [LEASES],
    "debt_due": [
        ("DebtCurrent",),
        ("LongTermDebtCurrent",),
        ("LongTermDebtAndCapitalLeaseObligationsCurrent",),
    ],
    "equity": [
        ("StockholdersEquity",),
        ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",),
    ],
    "outside_owners": [("MinorityInterest",)],
    "preferred": [("PreferredStockValue",)],
}
LABELS = FLOWS | BALANCES


@dataclass(frozen=True)
class Filings:
    """One company's reported dollar amounts, by label and period. The latest filing wins."""

    amounts: dict[str, dict[Period, float]]
    year_ends: list[pd.Timestamp]  # from yearly reports, oldest first

    @property
    def period_ends(self) -> list[pd.Timestamp]:
        """The ends of all periods with a cash flow, oldest first."""
        labels = [label for label, *_ in FLOWS["operating_cash"]]
        return sorted({end for label in labels for _, end in self.amounts.get(label, {})})

    def balance(self, label: str, end: pd.Timestamp) -> float | None:
        return self.amounts.get(label, {}).get((None, end))

    def flow(self, label: str, end: pd.Timestamp) -> float | None:
        """The 12 months to `end`: as reported, or last year plus this year so far, less the
        same months of last year. None if a part is missing."""
        found = {period: v for period, v in self.amounts.get(label, {}).items() if period[0]}
        for (start, finish), value in found.items():
            if finish == end and _near(finish - start, YEAR):
                return value
        # The longest period to `end` runs from the start of the fiscal year.
        so_far = min((period for period in found if period[1] == end), default=None)
        if so_far is None:
            return None
        whole = before = None
        for (start, finish), value in found.items():
            if _near(start, so_far[0] - YEAR):
                if _near(finish, end - YEAR):
                    before = value
                elif _near(finish, so_far[0]):
                    whole = value
        if whole is None or before is None:
            return None
        return whole + found[so_far] - before


def _near(a, b) -> bool:
    return abs(a - b) <= SAME_DATE


def parse_filings(company_facts: dict) -> Filings:
    """The labels used here, from the SEC's "company facts" document."""
    reported = company_facts["facts"].get("us-gaap", {})
    wanted = {label for choices in LABELS.values() for labels in choices for label in labels}
    amounts, year_ends = {}, set()
    for label in wanted & reported.keys():
        rows = sorted(reported[label]["units"].get("USD", []), key=lambda row: row["filed"])
        amounts[label] = {}
        for row in rows:
            start = pd.Timestamp(row["start"]) if "start" in row else None
            end = pd.Timestamp(row["end"])
            amounts[label][(start, end)] = float(row["val"])
            yearly = start is not None and _near(end - start, YEAR)
            if (label,) in FLOWS["operating_cash"] and yearly and row["form"].startswith("10-K"):
                year_ends.add(end)
    return Filings(amounts, sorted(year_ends))


def fetch_filings(cik: int) -> Filings:
    return parse_filings(sec.get_json(f"api/xbrl/companyfacts/CIK{cik:010d}.json"))


def _parts(filings: Filings, column: str, labels: Labels, end: pd.Timestamp) -> dict[str, float]:
    """The amounts reported under each of `labels` for the 12 months to, or balance at, `end`."""
    read: Callable = filings.flow if column in FLOWS else filings.balance
    values = {label: read(label, end) for label in labels}
    return {label: value for label, value in values.items() if value is not None}


class Choice(NamedTuple):
    """Labels that add up to a figure, and those of them in use when they were compared."""

    labels: Labels
    in_use: Labels


def _candidates(filings: Filings, column: str, end: pd.Timestamp) -> Iterator[tuple[Choice, float]]:
    """Each choice of labels whose first one is reported, with its total."""
    for labels in LABELS[column]:
        parts = _parts(filings, column, labels, end)
        if labels[0] in parts:
            yield Choice(labels, tuple(parts)), sum(parts.values())


def _gap(value: float, reference: float) -> float:
    """Relative difference; two zeros agree."""
    if value == reference:
        return 0.0
    return abs(value - reference) / abs(reference) if reference else np.inf


def _match_dates(filings: Filings, years: pd.DataFrame) -> dict[pd.Timestamp, pd.Timestamp]:
    """Yahoo's year end -> the company's own date for it."""
    return {end: own for end in years.index for own in filings.year_ends if _near(end, own)}


def trusted_labels(filings: Filings, years: pd.DataFrame) -> dict[str, list[Choice]]:
    """For each column, the labels that agree with Yahoo's `years`, the closest first.

    Judged on the latest year both have. Where Yahoo never has the figure, every label in use.
    """
    dates = _match_dates(filings, years)
    out = {}
    for column in LABELS:
        for end in sorted(dates, reverse=True):
            choices = dict(_candidates(filings, column, dates[end]))
            reference = years.loc[end, column]
            if choices and pd.notna(reference):
                gaps = {choice: _gap(value, reference) for choice, value in choices.items()}
                out[column] = sorted((c for c in gaps if gaps[c] <= TRUSTED), key=gaps.get)
                break
            out.setdefault(column, list(choices))
    return out


def _figures(
    filings: Filings, trusted: dict[str, list[Choice]], end: pd.Timestamp
) -> dict[str, float]:
    """Trusted figures for the 12 months to `end`.

    A total needs all the parts it had before. A part that is new, such as a loan that is now due
    within a year, counts too.
    """
    out = {}
    for column, choices in trusted.items():
        for choice in choices:
            parts = _parts(filings, column, choice.labels, end)
            if parts.keys() >= set(choice.in_use):
                out[column] = sum(parts.values())
                break
    return out


def _has_borrowed(filings: Filings, since: pd.Timestamp) -> bool:
    """Whether any debt other than leases was reported from `since` on."""
    labels = {label for choice in BALANCES["debt"] for label in choice if "Lease" not in label}
    labels.add("LongTermDebtAndCapitalLeaseObligations")
    amounts = [filings.amounts.get(label, {}) for label in labels]
    return any(value for found in amounts for (_, end), value in found.items() if end >= since)


def add_filings(held: Accounts, filings: Filings) -> Accounts:
    """Yahoo's accounts with blanks filled, and newer periods added, from SEC filings."""
    trusted = trusted_labels(filings, held.years)
    never_borrowed = only_leases(held.years)
    years, recent, from_sec = held.years.copy(), held.recent.copy(), set()

    def fill(table: pd.DataFrame, own_end: pd.Timestamp) -> None:
        end = next((known for known in table.index if _near(known, own_end)), own_end)
        figures = _figures(filings, trusted, own_end)
        if never_borrowed and not _has_borrowed(filings, own_end - YEAR):
            figures.setdefault("debt", 0.0)
        for column, value in figures.items():
            if end not in table.index or pd.isna(table.loc[end, column]):
                table.loc[end, column] = value
                from_sec.add((end, column))

    for own_end in filings.year_ends:
        if own_end >= held.years.index[0] - SAME_DATE:
            fill(years, own_end)
    since = max([held.years.index[-1], *filings.year_ends])
    quarters = [end for end in filings.period_ends if end > since + SAME_DATE]
    for own_end in quarters:
        # Yahoo's newest balance sheet can be a quarter behind its sales, so fill both dates.
        if own_end == quarters[-1] or any(_near(own_end, known) for known in held.recent.index):
            fill(recent, own_end)
    return replace(
        held, years=years.sort_index(), recent=recent.sort_index(), from_sec=frozenset(from_sec)
    )


def differences(held: Accounts, filings: Filings) -> tuple[pd.Timestamp | None, pd.DataFrame]:
    """(year, table): the latest year both have, and the figures that differ by over 2%.

    `held` is Yahoo's accounts, before `add_filings`. The table has a row for each column that
    differs, with both figures and the gap. The closest SEC label is the one compared.
    """
    dates = {
        end: own
        for end, own in _match_dates(filings, held.years).items()
        if held.years.loc[end, COMPLETE_YEAR].notna().all()
    }
    rows = {}
    end = max(dates, default=None)
    for column in LABELS if dates else []:
        reference = held.years.loc[end, column]
        choices = [value for _, value in _candidates(filings, column, dates[end])]
        if choices and pd.notna(reference):
            closest = min(choices, key=lambda value: _gap(value, reference))
            change = (closest - reference) / abs(reference) if reference else np.nan
            if _gap(closest, reference) > DIFFERENT:
                rows[column] = {YAHOO: reference, SEC: closest, "gap": change}
    return end, pd.DataFrame.from_dict(rows, orient="index", columns=[YAHOO, SEC, "gap"])


@dataclass(frozen=True)
class CheckedAccounts:
    """One company's accounts from both sources, and how far the two agree."""

    accounts: Accounts
    compared: pd.Timestamp | None  # the year end compared; None if SEC filings were not used
    differences: pd.DataFrame  # as from `differences`


def fetch_checked_accounts(ticker: str, cik: int | None) -> CheckedAccounts:
    """Yahoo's accounts, completed and checked with SEC filings where they can be read.

    ValueError if neither source has a complete year.
    """
    held = fetch_accounts(ticker)
    filings = Filings({}, [])
    if cik is not None:
        try:
            filings = fetch_filings(cik)
        except Exception as exc:  # Yahoo's accounts are still useful alone
            log.warning("%s: no SEC accounts: %r", ticker, exc)
    year, table = differences(held, filings)
    return CheckedAccounts(complete(add_filings(held, filings)), year, table)
