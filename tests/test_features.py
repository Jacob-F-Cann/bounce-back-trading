import numpy as np
import pandas as pd
import pytest

from stockrec.config import FEATURES, Config
from stockrec.features import compute_features, get_calendar, make_labels
from stockrec.screen import apply_screen
from stockrec.synthetic import BENCHMARK, make_prices

COLUMNS = [*FEATURES, "dollar_vol_21", "vol_252", "range_21"]
CUTS = [260, 301, 399]  # calendar positions


@pytest.fixture(scope="module")
def prices():
    return make_prices("signal", n_tickers=6, n_days=450, seed=3)


@pytest.fixture(scope="module")
def full(prices):
    return compute_features(prices, BENCHMARK)


def dates_of(frame):
    return frame.index.get_level_values("date")


def panel(closes, volume=1e6):
    """A price panel from {ticker: list of closes}; NaN closes are missing bars."""
    frame = pd.DataFrame(closes, dtype="float64")
    frame.index = pd.bdate_range("2020-01-01", periods=len(frame)).as_unit("ns")
    close = frame.rename_axis(index="date", columns="ticker").stack().dropna()
    out = pd.DataFrame({c: close for c in ["open", "high", "low", "close"]})
    out["volume"] = volume
    return out.sort_index()


def walk(n, seed):
    return 100 * np.cumprod(1 + np.random.default_rng(seed).normal(0, 0.01, n))


def test_full_grid_and_schema(prices, full):
    calendar = get_calendar(prices, BENCHMARK)
    assert list(full.columns) == COLUMNS
    assert (full.dtypes == "float64").all()
    assert full.index.names == ["date", "ticker"]
    assert len(full) == len(calendar) * 6
    assert full.index.is_monotonic_increasing and full.index.is_unique
    assert BENCHMARK not in full.index.get_level_values("ticker")
    assert full.loc[calendar[0]].isna().all().all()
    assert full.loc[calendar[-1]].notna().all().all()
    assert make_labels(prices, BENCHMARK, 21).index.equals(full.index)


@pytest.mark.parametrize("cut", CUTS)
def test_truncation_does_not_change_the_past(prices, full, cut):
    date = get_calendar(prices, BENCHMARK)[cut]
    truncated = compute_features(prices[dates_of(prices) <= date], BENCHMARK)
    pd.testing.assert_frame_equal(truncated, full[dates_of(full) <= date], check_exact=True)


@pytest.mark.parametrize("cut", CUTS)
def test_future_corruption_does_not_change_the_past(prices, full, cut):
    date = get_calendar(prices, BENCHMARK)[cut]
    corrupted = prices.copy()
    after = dates_of(prices) > date
    noise = np.random.default_rng(0).uniform(0.2, 5.0, (after.sum(), 5))
    corrupted.loc[after] = corrupted.loc[after] * noise
    changed = compute_features(corrupted, BENCHMARK)
    past = dates_of(full) <= date
    pd.testing.assert_frame_equal(changed[past], full[past], check_exact=True)
    assert not changed[~past].equals(full[~past])


def test_scale_invariance(prices, full):
    scaled = prices.copy()
    mine = scaled.index.get_level_values("ticker") == "SYN_002"
    scaled.loc[mine, ["open", "high", "low", "close"]] *= 0.1
    scaled.loc[mine, "volume"] *= 10
    pd.testing.assert_frame_equal(compute_features(scaled, BENCHMARK), full, rtol=1e-9)


def test_hand_computed_values():
    n = 260
    bench = walk(n, 1)
    up = np.arange(1, n + 1) + 100.0
    peak = np.full(n, 100.0)
    peak[100] = 200.0
    peak[-1] = 150.0
    table = panel({"BM": bench, "UP": up, "FLAT": [50.0] * n, "PEAK": peak, "COPY": bench})
    last = compute_features(table, "BM").loc[get_calendar(table, "BM")[-1]]
    assert last.loc["UP", "ret_5"] == pytest.approx(up[-1] / up[-6] - 1)
    assert last.loc["UP", "mom_12_1"] == pytest.approx(up[-22] / up[-253] - 1)
    assert last.loc["UP", "drawdown_252"] == 0
    assert last.loc["PEAK", "drawdown_252"] == pytest.approx(-0.25)
    assert last.loc["UP", "rsi_14"] == 100
    assert last.loc["FLAT", "rsi_14"] == 50
    assert last.loc["COPY", "beta_126"] == pytest.approx(1.0)


def test_rsi_mixed_moves():
    closes = [100.0]
    for i in range(20):
        closes.append(closes[-1] + (3.0 if i % 2 else -1.0))
    table = panel({"BM": closes, "A": closes})
    assert compute_features(table, "BM")["rsi_14"].iloc[-1] == pytest.approx(75.0)


def test_gaps_and_late_listing():
    n = 600
    closes = {name: walk(n, i) for i, name in enumerate(["BM", "SHORT", "LONG", "LATE"])}
    closes["SHORT"][300:303] = np.nan
    closes["LONG"][300:310] = np.nan
    closes["LATE"][:100] = np.nan
    table = panel(closes)
    calendar = get_calendar(table, "BM")
    out = compute_features(table, "BM")
    short, long, late = (out.xs(t, level="ticker") for t in ["SHORT", "LONG", "LATE"])

    # A 3-day gap is filled: every feature exists; filled days count as zero volume.
    assert short.iloc[300:330].notna().all().all()
    assert short["ret_5"].iloc[302] == pytest.approx(
        closes["SHORT"][299] / closes["SHORT"][297] - 1
    )
    assert short["volume_trend"].iloc[302] < short["volume_trend"].iloc[299]

    # A 10-day gap: 5 days filled, then NaN, and windows stay NaN while they span the hole.
    # Five filled days have zero volume, so volume_trend is log(0), reported as NaN.
    assert long.iloc[304].drop("volume_trend").notna().all()
    assert np.isnan(long["volume_trend"].iloc[304])
    assert long.iloc[305:310].isna().all().all()
    assert long[["vol_63", "dist_sma_200", "beta_126"]].iloc[320].isna().all()
    assert long.iloc[-1].notna().all()

    # Late listing: nothing before the first bar, and each window fills on time.
    assert late.iloc[:100].isna().all().all()
    for column, first in [("ret_5", 105), ("vol_21", 121), ("mom_12_1", 352), ("beta_126", 226)]:
        assert late[column].first_valid_index() == calendar[first]


def test_zero_volume_gives_nan_not_inf():
    table = panel({"BM": walk(80, 0), "A": walk(80, 1)}, volume=0.0)
    out = compute_features(table, "BM")
    assert out["volume_trend"].isna().all()
    assert not np.isinf(out.to_numpy()).any()


def test_label_timing():
    bench = [100, 100, 101, 102, 103, 104, 105]
    stock = [10.0, 20.0, 21.0, 22.0, 18.0, 19.0, 30.0]
    table = panel({"BM": bench, "A": stock})
    calendar = get_calendar(table, "BM")
    labels = make_labels(table, "BM", horizon=2).xs("A", level="ticker")

    # t=0: enter at close[1], exit at close[3]; t=1: close[2] to close[4].
    expected = [
        (22 / 20 - 1) - (102 / 100 - 1),
        (18 / 21 - 1) - (103 / 101 - 1),
        (19 / 22 - 1) - (104 / 102 - 1),
        (30 / 18 - 1) - (105 / 103 - 1),
    ]
    assert labels["excess_ret"].iloc[:4].to_list() == pytest.approx(expected)
    assert labels["beat"].iloc[:4].to_list() == [1.0, 0.0, 0.0, 1.0]
    assert list(labels["label_end"].iloc[:4]) == list(calendar[3:7])
    assert labels["label_end"].dtype == "datetime64[ns]"
    # The last horizon + 1 dates are not yet observed.
    assert labels.iloc[-3:].isna().all().all()
    assert labels["beat"].dtype == "float64"

    # close[t] itself does not affect the label at t.
    stock[0] = 999.0
    changed = make_labels(panel({"BM": bench, "A": stock}), "BM", horizon=2)
    pd.testing.assert_series_equal(changed.xs("A", level="ticker").iloc[0], labels.iloc[0])


def test_missing_price_label_is_nan_not_zero():
    stock = walk(40, 1)
    stock[10:25] = np.nan
    labels = make_labels(panel({"BM": walk(40, 0), "A": stock}), "BM", horizon=2)
    missing = labels["excess_ret"].isna()
    assert missing.iloc[15:21].all()
    assert labels.loc[missing, "beat"].isna().all()


def test_vol_252_and_range_21():
    n = 300
    closes = {"BM": walk(n, 0), "A": walk(n, 1)}
    closes["A"][280:283] = np.nan  # a gap that is filled
    table = panel(closes)
    spread = np.random.default_rng(2).uniform(0.001, 0.03, len(table))
    table["high"] = table["low"] * np.exp(spread)
    out = compute_features(table, "BM").xs("A", level="ticker")
    calendar = get_calendar(table, "BM")

    logs = pd.Series(spread, index=table.index).xs("A", level="ticker")
    logs = logs.reindex(calendar).fillna(0.0)  # filled days have no range
    assert out["range_21"].iloc[-1] == pytest.approx(np.sqrt((logs.iloc[-21:] ** 2).mean()))
    assert (logs.iloc[280:283] == 0).all()

    close = pd.Series(closes["A"]).ffill()
    returns = (close / close.shift() - 1).iloc[-252:]
    assert out["vol_252"].iloc[-1] == pytest.approx(returns.std(ddof=1) * np.sqrt(252))
    assert out["vol_252"].first_valid_index() == calendar[252]


def test_risk_features_are_not_screened_on(full):
    assert len(FEATURES) == 11
    blank = full.assign(vol_252=np.nan, range_21=np.nan)
    pd.testing.assert_frame_equal(apply_screen(blank, Config()), apply_screen(full, Config()))


def risk_labels(closes, horizon=5):
    return make_labels(panel(closes), "BM", horizon)


def test_high_vol_and_dropped_timing():
    n, h, t = 60, 5, 20
    closes = {name: walk(n, i) for i, name in enumerate(["BM", "A", "B", "C", "D", "E"])}
    labels = risk_labels(closes, h)
    calendar = labels.index.get_level_values("date").unique()

    # high_vol: the std of daily returns t+2 ... t+1+h, ranked over the five stocks.
    stds = {
        k: np.std(np.diff(v[t + 1 : t + h + 2]) / v[t + 1 : t + h + 1], ddof=1)
        for k, v in closes.items()
        if k != "BM"
    }
    wildest = max(stds, key=stds.get)
    now = labels.xs(calendar[t], level="date")["high_vol"]
    assert now.to_dict() == {k: float(k == wildest) for k in stds}

    # dropped: entry is close[t+1], and the worst close of t+2 ... t+1+h counts.
    flat = np.full(n, 100.0)
    for position, value in [(t + 1 + h, 89.0), (t, 50.0)]:
        stock = flat.copy()
        stock[position] = value
        one = risk_labels({"BM": flat, "A": stock}, h).xs("A", level="ticker")["dropped"]
        assert one.iloc[t] == float(position == t + 1 + h)
    stock = flat.copy()
    stock[t + 2 + h] = 50.0  # just past the window
    one = risk_labels({"BM": flat, "A": stock}, h).xs("A", level="ticker")["dropped"]
    assert one.iloc[t] == 0 and one.iloc[t + 1] == 1

    # close[t] and everything after t+1+h leave the label at t alone; t+1+h does not.
    columns = ["high_vol", "dropped"]
    moved = {k: v.copy() for k, v in closes.items()}
    for v in moved.values():
        v[t] *= 3
        v[t + h + 2 :] *= np.random.default_rng(5).uniform(0.2, 5.0, n - t - h - 2)
    other = risk_labels(moved, h)
    at_t = labels.index.get_level_values("date") == calendar[t]
    pd.testing.assert_frame_equal(other.loc[at_t, columns], labels.loc[at_t, columns])
    quiet = min(stds, key=stds.get)
    moved[quiet][t + h + 1] *= 0.5
    changed = risk_labels(moved, h).xs(calendar[t], level="date")
    assert changed.loc[quiet, "high_vol"] == 1 and changed.loc[quiet, "dropped"] == 1

    # The last h + 1 dates are not yet observed.
    last = labels[columns].groupby(level="date").count().sum(axis=1)
    assert (last.iloc[-(h + 1) :] == 0).all() and last.iloc[-(h + 2)] > 0


def test_missing_price_risk_labels_are_nan():
    stock = walk(40, 1)
    stock[10:25] = np.nan
    labels = risk_labels({"BM": walk(40, 0), "A": stock}, 2)[["high_vol", "dropped"]]
    assert labels.iloc[15:21].isna().all().all()
    assert labels.iloc[:5].notna().all().all()


def test_rows_stay_in_order_when_later_dates_are_cut_off():
    """The 5% day model sets rows aside by position, so their order must not depend on the cut."""
    first_day = {"AAA": 5, "BBB": 25, "CCC": 0, BENCHMARK: 0}  # the cut leaves BBB without rows
    closes = {name: walk(30, seed=day) for name, day in first_day.items()}
    for name, day in first_day.items():
        closes[name][:day] = np.nan
    prices = panel(closes)
    dates = prices.index.get_level_values("date")
    for known in (prices, prices[dates <= dates.unique()[20]]):
        assert compute_features(known, BENCHMARK).index.is_monotonic_increasing
        assert make_labels(known, BENCHMARK, 5).index.is_monotonic_increasing
