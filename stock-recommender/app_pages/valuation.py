"""Valuation page: what a share is worth under stated assumptions, and what its price assumes."""

from dataclasses import replace
from typing import NamedTuple

import pandas as pd
import streamlit as st

from app_pages import loading
from app_pages.view import View
from stockrec import accounts, currency, exposure, synthetic, valuation
from stockrec.accounts import SEC, YAHOO, Accounts
from stockrec.sec_accounts import CheckedAccounts
from stockrec.valuation import Company, Drivers
from ui import charts
from ui.components import Figure, chart, figures

GRID_COSTS = [-0.02, -0.01, 0.0, 0.01, 0.02]  # steps around the chosen cost of equity
ITEMS = {  # accounts column -> name shown
    "sales": "Sales",
    "operating_profit": "Operating profit",
    "pretax": "Profit before tax",
    "tax": "Tax",
    "interest": "Interest",
    "net_income": "Net income",
    "depreciation": "Depreciation",
    "operating_cash": "Operating cash flow",
    "capital_spending": "Capital spending",
    "stock_pay": "Stock pay",
    "dividends": "Dividends",
    "cash": "Cash and short-term investments",
    "debt": "Debt, with leases",
    "leases": "Leases",
    "debt_due": "Debt due within a year",
    "equity": "Equity",
    "outside_owners": "Outside owners",
    "preferred": "Preferred stock",
}
GRID_GROWTHS = [-0.015, -0.01, -0.005, 0.0, 0.005]  # around the chosen growth after year 10


class Input(NamedTuple):
    """One assumption the viewer can change. Rates are shown in percent."""

    label: str
    low: float
    high: float
    help: str
    percent: bool = True


INPUTS = {
    "growth_early": Input(
        "Sales growth, years 1-5 (%)",
        -30.0,
        60.0,
        "Starts at the average growth of the accounts held, kept between -5% and 15%.",
    ),
    "growth_late": Input(
        "Sales growth, years 6-10 (%)", -30.0, 60.0, "Starts halfway to the long-run rate."
    ),
    "growth_forever": Input(
        "Growth after year 10 (%)", -10.0, 6.0, "Forever, so it should not outrun the economy."
    ),
    "margin": Input(
        "Operating margin by year 5 (%)",
        0.0,
        90.0,
        "Operating profit as a share of sales. Starts at the latest 12 months'.",
    ),
    "cost_of_equity": Input(
        "Cost of equity (%)",
        2.0,
        30.0,
        "The yearly return you would require for owning the share. 8.5% is a common round "
        "figure, not a measured one.",
    ),
    "return_on_new": Input(
        "Return on new investment (%)",
        1.0,
        100.0,
        "Yearly after-tax profit on each new dollar invested. Lower means growth costs more cash.",
    ),
    "dividend_growth": Input(
        "Dividend growth (%)", -30.0, 60.0, "Used for the yearly return only."
    ),
    "exit_multiple": Input(
        "Sale price in year 10 (x EBITDA)",
        0.0,
        500.0,
        "The whole company's value over its profit before depreciation. Starts at today's "
        "multiple. Used for the yearly return only.",
        percent=False,
    ),
}


def render(view: View) -> None:
    st.info(
        "Every value here follows from the assumptions below. None of it has been tested "
        "against what prices did next, and none of it affects the rankings. The starting "
        "assumptions are cautious: on 29 December 2026 they put about three in four stocks below "
        "their price. A low value may say more about the assumptions than about the company.",
        icon=":material/calculate:",
    )
    ticker = _pick_company(view)
    try:
        checked = loading.load_accounts(view.data.source, ticker)
    except Exception as exc:  # Yahoo's failures have many types
        st.warning(f"No accounts for {ticker}: {exc}")
        return
    held = checked.accounts
    _describe(held)
    if not view.data.synthetic:
        _sources(checked)
    try:
        company, notes = accounts.starting_point(held)
        price = _price(view, ticker)
    except ValueError as exc:
        st.warning(f"No value is given for {ticker}: {exc}.")
        _quality(held)
        return
    for text in notes:
        st.caption(text)
    drivers = _assumptions(view, ticker, company, held, price)
    if drivers.problem:
        st.warning(drivers.problem)
    else:
        _headline(company, drivers, held, price)
        _value_charts(view, company, drivers, price)
        _scenario_table(company, drivers, price)
    _quality(held)
    _refinancing(view, ticker, company, held)


def _pick_company(view: View) -> str:
    if view.data.synthetic:
        return "the example company"
    ranked = view.data.stocks
    first = next((ticker for ticker in view.watch if ticker in ranked), ranked[0])
    return st.selectbox(
        "Company",
        [*ranked, *view.prices_only],
        index=ranked.index(first),
        key="valued",
        width=260,
        persist_state="session",
        help="The stocks the app ranks, then your watchlist's other names. Funds have no accounts.",
    )


def _price(view: View, ticker: str) -> float:
    if view.data.synthetic:
        return synthetic.EXAMPLE_PRICE
    dollar = view.data.yardsticks[exposure.DOLLAR]
    close = view.data.all_close.reindex(columns=[ticker, dollar])  # blank without a rate
    price = currency.last_in_us_dollars(close[ticker], close[dollar])
    if currency.listed_in(ticker) == "CAD":
        listed = close[ticker].dropna().iloc[-1]
        st.caption(
            f"Its last price, C\\${listed:,.2f}, is \\${price:,.2f} in US dollars, the currency of "
            "its accounts."
        )
    return price


def _period(held: Accounts) -> str:
    kind = "year" if held.recent.empty else "four quarters"
    return f"{kind} to {held.latest.name:%d %b %Y}"


def _describe(held: Accounts) -> None:
    industry = f" · {held.industry}" if held.industry else ""
    st.subheader(held.name)
    st.caption(f"Accounts for the {_period(held)}{industry}")


def _sources(checked: CheckedAccounts) -> None:
    """Where the latest figures come from, and where the two sources disagree."""
    held = checked.accounts
    known = [column for column in ITEMS if pd.notna(held.latest[column])]
    used = {held.source(column) for column in known}
    title = "Where these figures come from: " + " and ".join(
        name for name in (YAHOO, SEC) if name in used
    )
    with st.expander(title, icon=":material/fact_check:"):
        latest = {
            ITEMS[column]: {
                "Latest figure": _money(held.latest[column]),
                "Source": held.source(column),
            }
            for column in known
        }
        st.table(
            pd.DataFrame.from_dict(latest, orient="index"),
            alt=f"Each figure for the {_period(held)} and its source",
        )
        if checked.compared is None:
            st.caption("There were no SEC filings to compare Yahoo's figures with.")
            return
        year = f"the year to {checked.compared:%d %b %Y}"
        if checked.differences.empty:
            st.caption(f"Yahoo and the company's SEC filings agree within 2% for {year}.")
            return
        st.markdown(f"**Where Yahoo and the SEC differ by more than 2%, for {year}**")
        st.table(
            pd.DataFrame(
                {
                    ITEMS[column]: {
                        YAHOO: _money(row[YAHOO]),
                        SEC: _money(row[SEC]),
                        "Difference": "n/a" if pd.isna(row["gap"]) else f"{row['gap']:+.1%}",
                    }
                    for column, row in checked.differences.iterrows()
                }
            ).T,
            alt=f"Figures on which Yahoo and the SEC differ for {year}",
        )
        st.caption(
            "Most differences are definitions, not errors: Yahoo leaves one-off costs out of "
            "operating profit and adds leases to debt. The value uses Yahoo's figure where it "
            "has one for the period."
        )


def _assumptions(
    view: View, ticker: str, company: Company, held: Accounts, price: float
) -> Drivers:
    """The viewer's assumptions, starting from defaults drawn from the accounts."""
    if view.data.synthetic:
        start = synthetic.EXAMPLE_DRIVERS
    else:
        start = accounts.default_drivers(company, held.years, price)
    chosen = {}
    with st.expander("Assumptions: change any of them", icon=":material/tune:", expanded=True):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            for name, field in INPUTS.items():
                scale = 100 if field.percent else 1
                value = round(scale * float(getattr(start, name)), 1)
                entered = st.number_input(
                    field.label,
                    min_value=field.low,
                    max_value=field.high,
                    value=min(max(value, field.low), field.high),
                    step=0.5,
                    format="%.1f",
                    help=field.help,
                    key=f"assume_{name}_{ticker}",
                    width=250,
                    persist_state="session",
                )
                chosen[name] = entered / scale
    return Drivers(**chosen)


def _percent(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{value:.1%}"


def _share_price(value: float) -> str:
    return f"${value:,.2f}" if value >= 0 else f"-${-value:,.2f}"


def _headline(company: Company, drivers: Drivers, held: Accounts, price: float) -> None:
    value = valuation.share_value(company, drivers)
    implied = valuation.implied_growth(company, drivers, price)
    earned = valuation.shareholder_return(company, drivers, price)
    later = value.later_years / value.total if value.total > 0 else float("nan")
    figures(
        Figure("Last price", _share_price(price)),
        Figure("Base value", _share_price(value.total), "If every assumption came true."),
        Figure(
            "Price assumes",
            " or ".join(_percent(growth) for growth in implied) or "No answer",
            "Steady yearly sales growth for ten years that makes the value equal the price, "
            "with the other assumptions unchanged. Searched from -30% to 60%.",
        ),
        Figure(
            "Past growth",
            _percent(accounts.past_growth(held.years)),
            f"Sales growth a year, {held.years.index[0]:%Y} to {held.years.index[-1]:%Y}.",
        ),
        Figure(
            "Yearly return",
            _percent(earned),
            "From buying at the last price, taking the dividends and selling after ten years.",
        ),
        Figure(
            "After year 10",
            "n/a" if pd.isna(later) else f"{later:.0%}",
            "The share of the value that comes from after year 10, the most distant guesses.",
        ),
    )


def _value_charts(view: View, company: Company, drivers: Drivers, price: float) -> None:
    look = {"mode": view.mode, "synthetic": view.data.synthetic}
    cases = valuation.scenarios(drivers)
    values = pd.Series(
        {name: valuation.share_value(company, case).total for name, case in cases.items()},
        name="value",
    )
    curve = valuation.value_by_growth(company, drivers)
    implied = valuation.implied_growth(company, drivers, price)
    left, right = st.columns(2)
    with left:
        fig = charts.scenario_values(values, price, **look)
        chart(fig, "scenarios", "Value of a share in the bear, base and bull cases", values)
    with right:
        fig = charts.value_by_growth(curve, price, implied, **look)
        chart(fig, "implied", "Value of a share against yearly sales growth", curve)
    costs = [round(drivers.cost_of_equity + step, 4) for step in GRID_COSTS]
    growths = [round(drivers.growth_forever + step, 4) for step in GRID_GROWTHS]
    grid = valuation.sensitivity(company, drivers, costs, growths)
    fig = charts.value_grid(grid, price, **look)
    chart(fig, "grid", "Value of a share by cost of equity and growth after year 10")


def _scenario_table(company: Company, drivers: Drivers, price: float) -> None:
    st.subheader("The three cases")
    rows = {}
    for name, case in valuation.scenarios(drivers).items():
        rows[name] = {
            "Growth, years 1-5": _percent(case.growth_early),
            "Growth, years 6-10": _percent(case.growth_late),
            "Growth after": _percent(case.growth_forever),
            "Margin": _percent(case.margin),
            "Sale multiple": f"{case.exit_multiple:.2f}x",
            "Sale price, year 10": _share_price(valuation.exit_price(company, case)),
            "Yearly return": _percent(valuation.shareholder_return(company, case, price)),
        }
    st.table(pd.DataFrame(rows).T, alt="Assumptions and results of the three cases")
    st.caption(
        "Bear and bull shift the base case by fixed steps. They are not the worst and best "
        "that could happen, and they have no probabilities."
    )


def _money(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    sign, size = "-" if value < 0 else "", abs(value)
    for unit, name in ((1e9, "B"), (1e6, "M")):
        if size >= unit:
            return f"{sign}${size / unit:,.1f}{name}"
    return f"{sign}${size:,.0f}"


def _quality(held: Accounts) -> None:
    """Cash, returns and debt, one column a year."""
    st.subheader("How good is the business?")

    def times(value: float) -> str:
        return "n/a" if pd.isna(value) else f"{value:.1f}x"

    rows = {
        "sales": ("Sales", _money),
        "margin": ("Operating margin", _percent),
        "free_cash": ("Free cash flow", _money),
        "owner_earnings": ("Free cash flow less stock pay", _money),
        "cash_conversion": ("Operating cash per dollar of profit", times),
        "return_on_capital": ("Return on capital", _percent),
        "return_on_new_capital": ("Return on newly added capital", _percent),
        "net_debt_to_ebitda": ("Net debt to EBITDA", times),
        "interest_cover": ("Operating profit to interest", times),
    }
    measures = accounts.quality_by_period(held)
    latest = None if held.recent.empty else held.latest.name
    table = pd.DataFrame(
        {
            f"{end:%b %Y}{' (4 quarters)' if end == latest else ''}": {
                label: form(year[name]) for name, (label, form) in rows.items()
            }
            for end, year in measures.iterrows()
        }
    )
    st.table(table, alt="Cash, returns and debt by period")
    st.caption(
        "n/a means a figure is missing or the ratio would mislead, such as a return on capital "
        "when capital is negative. The Equations page has each formula."
    )


def _refinancing(view: View, ticker: str, company: Company, held: Accounts) -> None:
    """Interest, its cover and the yearly cash cost if some debt moves to a new rate."""
    st.subheader("What if debt is refinanced at a new rate?")
    due = held.latest["debt_due"]
    if view.data.synthetic:
        company, due = replace(company, **synthetic.EXAMPLE_LOAN), 20e6
        st.caption("The example company has no debt, so this part imagines a $100M loan at 4%.")
    if not (company.debt > 0 and company.interest > 0):
        st.caption("This company reports no debt with a cost.")
        return
    rate = company.interest / company.debt
    share = 0 if pd.isna(due) else round(100 * min(due / company.debt, 1))
    with st.container(horizontal=True):
        refinanced = st.slider(
            "Share of debt refinanced (%)",
            0,
            100,
            share,
            help="Starts at the debt due within a year.",
            key=f"refinanced_{ticker}",
            width=360,
            persist_state="session",
        )
        new_rate = st.slider(
            "New interest rate (%)",
            0.0,
            15.0,
            min(round(100 * rate + 2, 1), 15.0),
            step=0.1,
            format="%.1f",
            help=f"The average cost today is {rate:.1%}. Starts 2 points above it.",
            key=f"new_rate_{ticker}",
            width=360,
            persist_state="session",
        )
    profit = company.sales * company.margin
    result = valuation.refinance(
        company.debt,
        rate,
        profit,
        company.tax_rate,
        company.debt * refinanced / 100,
        new_rate / 100,
    )
    figures(
        Figure("Debt", _money(company.debt)),
        Figure("Yearly interest", _money(result.interest), f"{_money(company.interest)} today."),
        Figure("Operating profit to interest", f"{result.coverage:.1f}x"),
        Figure("Change in yearly cash", _money(result.cash_change), "After tax relief."),
        key="refinancing",
    )
