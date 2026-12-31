"""How a strategy's trades did, as tables and as text, for docs/STRATEGY_PLAN.md."""

import numpy as np
import pandas as pd

from stockrec.trades import add_results

SPLIT = "2013-01-01"  # results are also shown before and after this day
DEAR = 25.0  # the higher cost each way, in hundredths of a percent
FAILURE = -0.50  # what a trade in a company that failed is taken to lose
SHOWN = {
    "trades": "Trades",
    "result": "Against the average stock",
    "tstat": "t",
    "net": "Return",
    "winners": "Winners",
    "win": "Average win",
    "loss": "Average loss",
    "worst": "Worst 5%",
    "days": "Days held",
}


def monthly_tstat(values: pd.Series, dates: pd.Series) -> float:
    """t-statistic of the mean that treats all trades of one month as a single event."""
    months = dates.dt.to_period("M")
    if months.nunique() < 2:
        return np.nan
    sums = (values - values.mean()).groupby(months).sum()
    error = np.sqrt((sums**2).sum()) / len(values)
    return float(values.mean() / error) if error > 1e-12 else np.nan


def summarise(trades: pd.DataFrame) -> dict[str, float]:
    """The figures of SHOWN for trades that went through `add_results`."""
    net = trades["net"]
    n_worst = max(1, round(len(trades) * 0.05))
    return {
        "trades": len(trades),
        "result": trades["result"].mean(),
        "tstat": monthly_tstat(trades["result"], trades["signal"]),
        "net": net.mean(),
        "winners": (net > 0).mean(),
        "win": net[net > 0].mean(),
        "loss": net[net <= 0].mean(),
        "worst": net.nsmallest(n_worst).mean(),
        "days": trades["days"].median(),
    }


def failures_to_break_even(trades: pd.DataFrame) -> float:
    """Extra trades losing half that would bring the result to zero; 0 if it is not above it."""
    return max(0.0, trades["result"].sum() / -FAILURE)


def strategy_tables(trades: pd.DataFrame, first_day: str, cost_bps: float) -> dict:
    """Summaries of the trades signalled from `first_day` on: overall, by period and by year."""
    trades = trades[trades["signal"] >= first_day]
    costed = add_results(trades, cost_bps)
    early = costed["signal"] < SPLIT
    periods = {
        "All": costed,
        "Before 2013": costed[early],
        "From 2013": costed[~early],
        "All, higher cost": add_results(trades, DEAR),
    }
    return {
        "periods": pd.DataFrame({name: summarise(rows) for name, rows in periods.items()}).T,
        "years": costed.groupby(costed["signal"].dt.year)["result"].agg(["size", "mean"]),
        "reasons": costed.groupby("reason")[["net", "result"]].agg(["size", "mean"]),
        "failures": failures_to_break_even(costed),
    }


def _cell(name: str, value: float) -> str:
    if name in ("trades", "days"):
        return f"{value:,.0f}"
    if name == "tstat":
        return f"{value:.1f}"
    return f"{value:.0%}" if name == "winners" else f"{value:+.2%}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [f"| {' | '.join(row)} |" for row in [header, ["---"] * len(header), *rows]]


def format_tables(tables: dict) -> str:
    """The tables of one set of trades as markdown."""
    periods = [
        [str(name), *(_cell(column, row[column]) for column in SHOWN)]
        for name, row in tables["periods"].iterrows()
    ]
    years = [
        [str(year), f"{row['size']:.0f}", f"{row['mean']:+.2%}"]
        for year, row in tables["years"].iterrows()
    ]
    reasons = [
        [str(name), f"{row['net', 'size']:.0f}", f"{row['net', 'mean']:+.2%}"]
        for name, row in tables["reasons"].iterrows()
    ]
    lines = [
        *_table(["Period", *SHOWN.values()], periods),
        "",
        *_table(["Sold because of", "Trades", "Return"], reasons),
        "",
        *_table(["Year", "Trades", "Against the average stock"], years),
        "",
        f"Extra trades losing half that would erase the result: {tables['failures']:.0f}",
    ]
    return "\n".join(lines)
