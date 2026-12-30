import io
import json
import logging
import time
import urllib.request

import numpy as np
import pandas as pd
import pytest

from stockrec import earnings
from stockrec.synthetic import BENCHMARK, make_earnings, make_prices


def dates(*days):
    return pd.DataFrame({"ticker": "AAA", "date": pd.to_datetime(list(days)).as_unit("ns")})


def panel(closes):
    """Prices with only `close`, for AAA and the benchmark, on business days."""
    calendar = pd.bdate_range("2022-01-03", periods=len(closes)).as_unit("ns")
    index = pd.MultiIndex.from_product([calendar, ["AAA", BENCHMARK]], names=["date", "ticker"])
    values = np.ravel(np.column_stack([closes, np.full(len(closes), 100.0)]))
    return pd.DataFrame({"close": values}, index=index), calendar


def features(prices, table):
    out = earnings.earnings_features(prices, table, BENCHMARK, horizon=5)
    return out.xs("AAA", level="ticker")


def test_read_missing_and_good_file(tmp_path):
    empty = earnings.read_earnings(tmp_path / "none.csv")
    assert empty.empty and list(empty.columns) == ["ticker", "date"]
    path = tmp_path / "e.csv"
    path.write_text("ticker,date,estimated\n bbb ,2024-02-01,x\nAAA,2024-05-01,\n")
    table = earnings.read_earnings(path)
    assert table["ticker"].tolist() == ["AAA", "BBB"]
    assert str(table["date"].dtype) == "datetime64[ns]"


@pytest.mark.parametrize(
    "text", ["", "ticker,day\nA,2024-01-01\n", "ticker,date\nA,soon\n", "ticker,date\nA,\n"]
)
def test_malformed_file(tmp_path, text):
    path = tmp_path / "e.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match="ticker,date"):
        earnings.read_earnings(path)


def test_reaction_timing_by_hand():
    closes = np.full(200, 100.0)
    closes[41:] *= 1.10  # reaction to the filing at position 40, seen at close 41
    closes[101:] *= 0.80  # and to the one at position 100
    prices, calendar = panel(closes)
    out = features(prices, dates(calendar[40], calendar[100]))
    assert out["since"].iloc[:41].isna().all()
    assert out["since"].iloc[[41, 50, 101, 110]].tolist() == [0, 9, 0, 9]
    assert out["esize"].iloc[:101].isna().all()  # needs two reactions
    assert out["esize"].iloc[101] == pytest.approx((0.10 + 0.20) / 2)


def test_due_by_hand_and_known_in_advance():
    prices, calendar = panel(np.full(320, 100.0))
    out = features(prices, dates(calendar[40]))
    # a year after position 40 is 292: due from 8 days before up to the day before
    assert np.flatnonzero(out["due5"]).tolist() == list(range(284, 292))
    early = panel(np.full(290, 100.0))[0]  # position 292 is still in the future
    assert features(early, dates(calendar[40]))["due5"].iloc[284:].tolist() == [1.0] * 6


def test_filings_outside_the_calendar_and_tickers_without():
    prices, calendar = panel(np.full(320, 100.0))
    out = features(prices, dates("2012-05-01", "2030-01-01"))
    assert out.isna().all(axis=None)
    assert (features(prices, dates("2012-05-01", calendar[40]))["due5"].iloc[240:250] == 0).all()


@pytest.mark.parametrize("cut", [400, 700, 1001])
def test_no_look_ahead(cut):
    prices = make_prices("jump", n_tickers=5)
    filed = make_earnings(prices)
    calendar = prices.index.get_level_values("date").unique().sort_values()
    full = earnings.earnings_features(prices, filed, BENCHMARK, 5)
    past = full.index.get_level_values("date") <= calendar[cut]
    early = prices[prices.index.get_level_values("date") <= calendar[cut]]
    known = filed[filed["date"] <= calendar[cut]]
    pd.testing.assert_frame_equal(
        earnings.earnings_features(early, known, BENCHMARK, 5), full[past]
    )
    moved = filed.copy()  # other future filings and prices
    moved.loc[moved["date"] > calendar[cut], "date"] += pd.Timedelta(days=9)
    changed = prices.copy()
    changed.loc[changed.index.get_level_values("date") > calendar[cut], "close"] *= 3.0
    pd.testing.assert_frame_equal(
        earnings.earnings_features(changed, moved, BENCHMARK, 5)[past], full[past]
    )


def test_upcoming_by_hand():
    calendar = pd.bdate_range("2022-01-03", periods=300).as_unit("ns")
    filed = dates(calendar[10], calendar[50], calendar[52], calendar[200])
    out = earnings.upcoming(filed, calendar)
    ahead = pd.bdate_range(calendar[-1] + pd.Timedelta(days=1), periods=20).as_unit("ns")
    # a year after positions 50 and 52 is 2 and 4 days past the end; 10 is in the past
    assert out["date"].tolist() == [ahead[2], ahead[4]]
    assert out["estimated"].all() and list(out.columns) == ["ticker", "date", "estimated"]
    assert earnings.upcoming(filed.iloc[:0], calendar).empty
    assert earnings.upcoming(filed, calendar, days=3).empty


def page(*rows):
    keys = ("form", "items", "filingDate")
    return {key: [row[i] for row in rows] for i, key in enumerate(keys)}


SEC = {
    "CIK0000000001.json": {
        "filings": {
            "recent": page(
                ("8-K", "2.02,9.01", "2024-05-01"),
                ("8-K", "5.02", "2024-04-01"),
                ("10-Q", "2.02", "2024-03-01"),
            ),
            "files": [
                {"name": "old.json", "filingTo": "2023-01-01"},
                {"name": "ancient.json", "filingTo": "2004-08-01"},
            ],
        }
    },
    "old.json": page(("8-K", "2.02", "2022-02-01"), ("8-K", "2.02", "2021-11-01")),
}


@pytest.fixture
def sec(monkeypatch, tmp_path):
    """A fake opener. `fails` maps a file name to how often it fails before answering."""
    calls, fails, naps = [], {}, []

    def urlopen(request, timeout):
        name = request.full_url.rsplit("/", 1)[1]
        calls.append((name, request.get_header("User-agent")))
        if fails.get(name, 0) > 0 or name not in SEC:
            fails[name] = fails.get(name, 0) - 1
            raise OSError("HTTP 503")
        return io.BytesIO(json.dumps(SEC[name]).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(time, "sleep", naps.append)
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    (tmp_path / "ciks.csv").write_text("ticker,cik\nAAA,1\nBBB,2\n")
    return calls, fails, naps


def test_update_parses_retries_and_keeps_a_failing_ticker(sec, tmp_path, caplog):
    calls, fails, naps = sec
    fails["old.json"] = 2
    path = tmp_path / "data" / "earnings.csv"
    path.parent.mkdir()
    path.write_text("ticker,date\nAAA,2023-01-01\nBBB,2023-02-02\nZZZ,2023-03-03\n")
    with caplog.at_level(logging.WARNING):
        out = earnings.update_earnings(["AAA", "BBB", "CCC"], tmp_path / "ciks.csv", path)
    assert "BBB" in caplog.text and "CCC" in caplog.text and "AAA" not in caplog.text
    pd.testing.assert_frame_equal(out, earnings.read_earnings(path))
    rows = [f"{t} {d:%Y-%m-%d}" for t, d in out.itertuples(index=False)]
    expected = [
        "AAA 2021-11-01",
        "AAA 2022-02-01",
        "AAA 2024-05-01",
        "BBB 2023-02-02",
        "ZZZ 2023-03-03",
    ]
    assert rows == expected
    names = [name for name, _ in calls]
    assert names.count("old.json") == 3 and "ancient.json" not in names
    assert names.count("CIK0000000002.json") == 4
    assert {agent for _, agent in calls} == {"stock-recommender/0.1"}
    assert len(naps) == len(calls) and min(naps) >= 0.125  # at most 8 requests a second


def test_user_agent_from_the_environment(sec, tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "test-agent")
    earnings.update_earnings(["AAA"], tmp_path / "ciks.csv", tmp_path / "e.csv")
    assert {agent for _, agent in sec[0]} == {"test-agent"}
