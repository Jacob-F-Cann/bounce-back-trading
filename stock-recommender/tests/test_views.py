import numpy as np
import pandas as pd
import pytest

from stockrec import views
from stockrec.synthetic import BENCHMARK, make_prices

DATES = pd.bdate_range("2024-01-01", periods=300)


@pytest.fixture(scope="module")
def close():
    return views.close_table(make_prices("noise", n_tickers=8, n_days=300), BENCHMARK)


def table(**columns):
    return pd.DataFrame(columns, index=DATES[: len(next(iter(columns.values())))], dtype="float64")


def test_close_table_fills_short_gaps_forward_only():
    prices = make_prices("noise", n_tickers=2, n_days=30)
    days = prices.index.get_level_values("date").unique()
    holes = [(d, "SYN_001") for d in [days[0], *days[5:12]]]
    out = views.close_table(prices.drop(holes), BENCHMARK)
    assert np.isnan(out.at[days[0], "SYN_001"])  # never back-filled
    assert (out.loc[days[5:10], "SYN_001"] == out.at[days[4], "SYN_001"]).all()
    assert out.loc[days[10:12], "SYN_001"].isna().all()  # longer than five days
    assert list(out.index) == list(days)


def test_window_returns_and_drawdown():
    frame = table(A=[100, 110, 99], B=[10, np.nan, 20])
    assert views.window_returns(frame, 2).to_dict() == pytest.approx({"A": -0.01, "B": 1.0})
    assert views.window_returns(frame, 3).isna().all()
    assert views.drawdown(frame["A"]).tolist() == pytest.approx([0, 0, -0.1])


def test_group_index():
    frame = table(A=[100, 110, 110], B=[100, 90, np.nan], M=[100, 101, 102.01])
    out = views.group_index(frame, ["A"], "M")
    assert list(out.columns) == ["AI group", "Rest", "M"]
    assert out["AI group"].tolist() == pytest.approx([100, 110, 110])
    assert out["Rest"].tolist() == pytest.approx([100, 90, 90])
    assert out["M"].tolist() == pytest.approx([100, 101, 102.01])
    assert list(views.group_index(frame, [], "M").columns) == ["Rest", "M"]


def test_weekly_bars():
    days = pd.DatetimeIndex(["2024-01-02", "2024-01-04", "2024-01-16"], name="date")
    values = {"open": [1, 2, 3], "high": [5, 9, 4], "low": [1, 0.5, 2], "close": [2, 3, 4]}
    out = views.weekly_bars(pd.DataFrame(values | {"volume": [10, 20, 30]}, index=days))
    assert list(out.index) == list(days[1:])  # real dates, and no empty week
    assert out.iloc[0].tolist() == [1, 9, 0.5, 3, 30]


def test_spread_cone_shape(close):
    cone = views.spread_cone(close["SYN_001"])
    assert list(cone.columns) == ["lo80", "lo50", "mid", "hi50", "hi80"]
    assert len(cone) == 22 and (cone["mid"] == close["SYN_001"].iloc[-1]).all()
    width = np.log(cone["hi80"] / cone["mid"])
    np.testing.assert_allclose(width, -np.log(cone["lo80"] / cone["mid"]))
    np.testing.assert_allclose(width, width.iloc[1] * np.sqrt(np.arange(22)))
    assert views.spread_cone(close["SYN_001"].iloc[:63]).empty


def test_cone_coverage_is_near_80_percent():
    rng = np.random.default_rng(0)
    inside = total = 0
    for _ in range(60):
        series = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 600))))
        hit, count = views.cone_coverage(series)
        inside, total = inside + hit, total + count
    assert 0.75 < inside / total < 0.85
    assert views.cone_coverage(pd.Series([1.0] * 50)) == (0, 0)


def test_later_prices_do_not_change_earlier_output(close):
    changed = close.copy()
    changed.iloc[200:] *= np.linspace(1, 3, 100)[:, None]
    for call in (
        lambda c: views.drawdown(c),
        lambda c: views.group_index(c, ["SYN_001"], BENCHMARK),
    ):
        pd.testing.assert_frame_equal(call(close).iloc[:200], call(changed).iloc[:200])
    before = close.copy()
    views.cluster_corr(close, list(close.columns), BENCHMARK)
    pd.testing.assert_frame_equal(close, before)


def test_closest_and_cluster_order():
    rng = np.random.default_rng(1)
    market, a, b = rng.normal(0, 0.01, (3, 299))
    moves = {"A1": a, "B1": b, "A2": a, "B2": b, "M": np.zeros(299)}
    moves = {k: v + market + rng.normal(0, 0.002, 299) for k, v in moves.items()}
    frame = pd.DataFrame(moves, index=DATES[1:])
    frame["M"] = market
    prices = (1 + frame).cumprod().assign(EMPTY=np.nan)
    near = views.closest(prices, "A1", "M", n=2)
    assert near.index[0] == "A2" and len(near) == 2 and "A1" not in near.index
    order = list(views.cluster_corr(prices, ["A1", "B1", "EMPTY", "A2", "B2"], "M").index)
    assert "EMPTY" not in order and abs(order.index("A1") - order.index("A2")) == 1
    assert list(views.cluster_corr(prices, ["B1", "A1"], "M").index) == ["B1", "A1"]
    assert views.closest(prices, "EMPTY", "M").empty
    assert views.closest(prices.iloc[-40:], "A1", "M").empty  # under half a window


def test_market_summary():
    returns = pd.Series({"A": 0.1, "B": -0.2, "C": 0.3, "D": np.nan, "M": 0.05})
    distance = pd.Series({"A": 0.2, "B": 0.1, "C": np.nan, "D": 0.5})
    out = views.market_summary(returns, "M", distance, 0.2)
    assert out.rising == pytest.approx(2 / 3) and out.median_return == pytest.approx(0.1)
    assert out.benchmark_return == 0.05 and out.frothy_share == pytest.approx(2 / 3)


def test_percentile_fingerprint():
    names = ["A", "B", "C", "D"]
    features = pd.DataFrame({c: [1.0, 2.0, 3.0, 4.0] for c in views.FINGERPRINT}, index=names)
    out = views.percentile_fingerprint(features, "B")
    assert list(out.index) == views.FINGERPRINT and (out == 50).all()


def test_probability_steps_reach_the_models_probability():
    steps = views.probability_steps(-1.0, pd.Series({"small": -0.2, "big": 1.5}))
    assert list(steps.index) == ["big", "small"]
    assert steps["before"].iloc[0] == pytest.approx(1 / (1 + np.exp(1.0)))
    assert steps["before"].iloc[1] == pytest.approx(steps["after"].iloc[0])
    assert steps["after"].iloc[-1] == pytest.approx(1 / (1 + np.exp(-0.3)))


def test_daily_moves_compare_the_last_day_with_the_days_before():
    days = pd.bdate_range("2024-01-01", periods=300)
    steady = pd.Series(100 * np.cumprod(np.where(np.arange(300) % 2, 1.01, 0.995)), days)
    jumped = steady.copy()
    jumped.iloc[-1] = jumped.iloc[-2] * 1.10
    recent = steady.where(np.arange(300) >= 280)
    close = pd.DataFrame({"STEADY": steady, "JUMPED": jumped, "FALLEN": 1 / jumped, "NEW": recent})
    out = views.daily_moves(close)
    assert out.loc["JUMPED", "change"] == pytest.approx(0.10)
    assert out.loc["JUMPED", "usual"] == out.loc["STEADY", "usual"]  # the jump itself is left out
    assert out.loc["JUMPED", "times_usual"] == pytest.approx(0.10 / out.loc["JUMPED", "usual"])
    assert out["mark"].to_dict() == {
        "STEADY": views.NEW_HIGH,
        "JUMPED": views.NEW_HIGH,
        "FALLEN": views.NEW_LOW,
        "NEW": "",
    }
    assert out.loc["NEW", ["times_usual", "from_high"]].isna().all()
