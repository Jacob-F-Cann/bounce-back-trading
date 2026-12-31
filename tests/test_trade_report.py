import numpy as np
import pandas as pd
import pytest

from stockrec import trade_report as report


def make(gross, dates, group=0.0):
    return pd.DataFrame(
        {"signal": pd.to_datetime(dates), "gross": gross, "group": group, "days": 10}
    ).assign(reason="stop")


def test_periods_years_and_costs():
    dates = ["2005-06-01", "2010-03-01", "2010-04-01", "2015-03-02", "2016-03-01"]
    tables = report.strategy_tables(make([9.0, 0.1, -0.1, 0.2, 0.0], dates), "2006-01-01", 0.0)
    periods = tables["periods"]
    assert periods["trades"].tolist() == [4, 2, 2, 4]  # 2005 is left out
    assert periods.loc["All", "result"] == pytest.approx(0.05)
    assert periods.loc["From 2013", "result"] == pytest.approx(0.10)
    assert periods.loc["All", "winners"] == 0.5
    assert periods.loc["All, higher cost", "net"] < periods.loc["All", "net"]
    assert tables["years"]["size"].to_dict() == {2010: 2, 2015: 1, 2016: 1}
    assert tables["failures"] == pytest.approx(0.2 / 0.5)
    text = report.format_tables(tables)
    assert "+5.00%" in text and "| 2015 | 1 | +20.00% |" in text


def test_a_losing_strategy_needs_no_failures_to_break_even():
    assert report.failures_to_break_even(pd.DataFrame({"result": [-0.1, 0.05]})) == 0


def test_trades_of_one_month_count_as_one_event():
    values = pd.Series([0.03, 0.01, 0.02, 0.0])
    alone = report.monthly_tstat(
        values, pd.Series(pd.date_range("2010-01-15", periods=4, freq="31D"))
    )
    copies = pd.Series(np.repeat(values.to_numpy(), 25))
    months = pd.Series(np.repeat(pd.date_range("2010-01-15", periods=4, freq="31D"), 25))
    assert report.monthly_tstat(copies, months) == pytest.approx(alone)
    assert np.isnan(report.monthly_tstat(values, pd.Series([pd.Timestamp("2010-01-15")] * 4)))
