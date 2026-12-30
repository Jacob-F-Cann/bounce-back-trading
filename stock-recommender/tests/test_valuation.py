"""The worked example of the valuation, whose published results are the expected values."""

from dataclasses import replace

import numpy as np
import pytest

from stockrec import accounts, valuation
from stockrec.synthetic import EXAMPLE_DRIVERS, EXAMPLE_PRICE, make_accounts

COMPANY, NOTES = accounts.starting_point(make_accounts())
CASES = valuation.scenarios(EXAMPLE_DRIVERS)


@pytest.mark.parametrize(
    "case, sales, ebitda, dividends, sold_at, earned, value",
    [
        ("Bear", 81.71, 12.26, 5.38, 9.63, 0.0001, 9.14),
        ("Base", 121.90, 24.38, 6.70, 23.20, 0.0816, 19.29),
        ("Bull", 164.78, 37.90, 7.49, 36.34, 0.1266, 27.65),
    ],
)
def test_worked_example(case, sales, ebitda, dividends, sold_at, earned, value):
    drivers = CASES[case]
    years = valuation.forecast(COMPANY, drivers)
    assert years["sales"].iloc[-1] / 1e6 == pytest.approx(sales, abs=0.006)
    assert years["ebitda"].iloc[-1] / 1e6 == pytest.approx(ebitda, abs=0.006)
    assert years["dividend"].sum() == pytest.approx(dividends, abs=0.006)
    assert valuation.exit_price(COMPANY, drivers) == pytest.approx(sold_at, abs=0.006)
    rate = valuation.shareholder_return(COMPANY, drivers, EXAMPLE_PRICE)
    assert rate == pytest.approx(earned, abs=0.0001)
    assert valuation.share_value(COMPANY, drivers).total == pytest.approx(value, abs=0.006)


def test_parts_add_up_and_claims_reduce_the_value():
    value = valuation.share_value(COMPANY, EXAMPLE_DRIVERS)
    assert value.first_years == pytest.approx(7.88, abs=0.006)
    assert value.later_years == pytest.approx(11.41, abs=0.006)
    claimed = replace(COMPANY, cash=30e6, other_claims=50e6)
    assert valuation.share_value(claimed, EXAMPLE_DRIVERS).total == pytest.approx(value.total - 2)


def test_debt_at_the_cost_of_equity_costs_its_face_value():
    # Untaxed interest at rate k, paid forever, is worth exactly the debt.
    untaxed = replace(COMPANY, tax_rate=0.0)
    indebted = replace(untaxed, debt=40e6, interest=40e6 * EXAMPLE_DRIVERS.cost_of_equity)
    without, with_debt = (
        valuation.share_value(company, EXAMPLE_DRIVERS).total for company in (untaxed, indebted)
    )
    assert without - with_debt == pytest.approx(4.0)


def test_implied_growth_reproduces_the_price():
    (growth,) = valuation.implied_growth(COMPANY, EXAMPLE_DRIVERS, EXAMPLE_PRICE)
    assert growth == pytest.approx(-0.0210, abs=0.0001)
    steady = replace(EXAMPLE_DRIVERS, growth_early=growth, growth_late=growth)
    assert valuation.share_value(COMPANY, steady).total == pytest.approx(EXAMPLE_PRICE)
    assert valuation.implied_growth(COMPANY, EXAMPLE_DRIVERS, 1e6) == []


def test_sensitivity_grid():
    grid = valuation.sensitivity(COMPANY, EXAMPLE_DRIVERS, [0.055, 0.095], [0.005, 0.025])
    assert grid.to_numpy().round(2).tolist() == [[25.32, 33.06], [13.56, 14.39]]


@pytest.mark.parametrize(
    "change", [{"cost_of_equity": 0.025}, {"return_on_new": 0.02}, {"growth_forever": 0.07}]
)
def test_no_value_for_impossible_assumptions(change):
    drivers = replace(EXAMPLE_DRIVERS, **change)
    assert drivers.problem
    assert np.isnan(valuation.share_value(COMPANY, drivers).total)


def test_one_point_of_spread_is_enough():
    assert replace(EXAMPLE_DRIVERS, cost_of_equity=0.085, growth_forever=0.075).problem is None


def test_refinancing():
    result = valuation.refinance(100e6, 0.04, 16e6, 0.25, 20e6, 0.06)
    assert result.interest == pytest.approx(4.4e6)
    assert result.coverage == pytest.approx(3.64, abs=0.005)
    assert result.cash_change == pytest.approx(-300_000)
