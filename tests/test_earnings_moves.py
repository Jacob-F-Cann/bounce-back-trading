import numpy as np
import pandas as pd
import pytest

from stockrec import earnings_moves
from stockrec.views import Z80

DAYS = pd.bdate_range("2022-01-03", periods=200).as_unit("ns")


def closes(seed=0, swing=0.01):
    changes = np.random.default_rng(seed).normal(0, swing, len(DAYS))
    return pd.Series(100 * np.cumprod(1 + changes), index=DAYS)


def filed(*positions):
    return pd.Series(DAYS[list(positions)])


def test_size_runs_from_the_close_before_to_the_close_after():
    close = closes()
    close.iloc[101:] *= 0.8  # a fall after the close of day 100
    moves = earnings_moves.two_day_moves(close, filed(100))
    row = moves.loc[DAYS[100]]
    assert row["size"] == pytest.approx(abs(close.iloc[101] / close.iloc[99] - 1))
    assert row["size"] > 0 and row["beat"] and row["report"]


def test_usual_range_ignores_the_report_and_everything_later():
    close = closes()
    expected = Z80 * np.sqrt(2) * close.pct_change().iloc[37:100].std()
    changed = close.copy()
    changed.iloc[100:] *= 1.5
    for prices in (close, changed):
        moves = earnings_moves.two_day_moves(prices, filed(100))
        assert moves.loc[DAYS[100], "usual"] == pytest.approx(expected)


def test_only_days_with_a_full_window_and_a_close_after():
    moves = earnings_moves.two_day_moves(closes(), filed(10, 100, 199))
    assert moves.index[0] == DAYS[64] and moves.index[-1] == DAYS[198]
    assert moves.index[moves["report"]].tolist() == [DAYS[100]]
    assert moves["usual"].notna().all()


def test_filings_outside_trading_days_and_outside_the_prices():
    saturday = DAYS[104] + pd.Timedelta(days=1)
    dates = pd.Series([pd.Timestamp("2010-01-04"), saturday, pd.Timestamp("2030-01-02")])
    moves = earnings_moves.two_day_moves(closes(), dates)
    assert moves.index[moves["report"]].tolist() == [DAYS[105]]


def test_summary_leaves_moves_that_overlap_a_report_out_of_the_others():
    close = closes(swing=0.001)
    close.iloc[101:] *= 1.2
    moves = earnings_moves.two_day_moves(close, filed(100))
    assert moves.index[moves["near"]].tolist() == list(DAYS[99:102])
    out = earnings_moves.summary(moves)
    assert (out.reports, out.beat) == (1, 1.0)
    assert out.typical == pytest.approx(0.2, abs=0.01)
    assert out.typical_other < 0.01


def test_ordinary_moves_pass_the_range_about_one_time_in_five():
    days = pd.bdate_range("1990-01-01", periods=6000)
    changes = np.random.default_rng(1).normal(0, 0.01, len(days))
    close = pd.Series(np.cumprod(1 + changes), index=days)
    out = earnings_moves.summary(earnings_moves.two_day_moves(close, pd.Series(days[:0])))
    assert out.reports == 0 and np.isnan(out.beat)
    assert out.beat_other == pytest.approx(0.2, abs=0.03)


def test_short_or_empty_history_gives_no_moves():
    for close in (closes().iloc[:40], closes().iloc[:0]):
        assert earnings_moves.two_day_moves(close, filed(20)).empty
