import numpy as np
import pandas as pd
import pytest

from stockrec.config import FEATURES, Config
from stockrec.features import compute_features, get_calendar
from stockrec.screen import apply_screen
from stockrec.synthetic import BENCHMARK, make_prices

CFG = Config()
PASS = ["pass_history", "pass_liquidity", "pass_volatility", "pass_drawdown"]


def rows(*overrides):
    """One date, one ticker per dict; unspecified values pass every screen."""
    good = dict.fromkeys(FEATURES, 0.1) | {
        "vol_63": 0.2,
        "drawdown_252": -0.1,
        "dollar_vol_21": 1e9,
    }
    tickers = [f"T{i}" for i in range(len(overrides))]
    index = pd.MultiIndex.from_product(
        [pd.DatetimeIndex(["2024-01-02"]), tickers], names=["date", "ticker"]
    )
    return pd.DataFrame([good | o for o in overrides], index=index, dtype="float64")


@pytest.mark.parametrize(
    ("column", "at_limit", "beyond", "flag"),
    [
        ("dollar_vol_21", CFG.min_dollar_vol, CFG.min_dollar_vol - 1, "pass_liquidity"),
        ("vol_63", CFG.max_vol, CFG.max_vol + 0.001, "pass_volatility"),
        ("drawdown_252", CFG.max_drawdown, CFG.max_drawdown - 0.001, "pass_drawdown"),
    ],
)
def test_each_criterion_fails_on_its_own(column, at_limit, beyond, flag):
    out = apply_screen(rows({column: at_limit}, {column: beyond}), CFG)
    assert out[PASS + ["passed"]].iloc[0].all()
    failed = out[PASS].iloc[1]
    assert list(failed[~failed].index) == [flag]
    assert not out["passed"].iloc[1]


def test_missing_history():
    out = apply_screen(rows({}, {"ret_5": np.nan}, {"vol_63": np.nan}), CFG)
    assert out["pass_history"].to_list() == [True, False, False]
    assert out["passed"].to_list() == [True, False, False]
    assert not out["pass_volatility"].iloc[2]
    assert out["screen_score"].isna().to_list() == [False, True, True]
    assert out[PASS + ["passed"]].dtypes.eq("bool").all()


def test_screen_score_ranks_only_complete_rows():
    best = {"mom_12_1": 0.5, "vol_63": 0.1, "dist_sma_200": 0.3, "drawdown_252": -0.01}
    worst = {"mom_12_1": -0.5, "vol_63": 0.7, "dist_sma_200": -0.3, "drawdown_252": -0.4}
    incomplete = {"mom_12_1": 9.0, "ret_5": np.nan}
    out = apply_screen(rows(best, worst, incomplete), CFG)
    assert out["screen_score"].iloc[:2].to_list() == [1.0, 0.5]


def test_truncation_and_range():
    prices = make_prices("noise", n_tickers=12, n_days=400, seed=1)
    full = apply_screen(compute_features(prices, BENCHMARK), CFG)
    score = full["screen_score"].dropna()
    assert len(score) and score.between(0, 1).all()
    assert full["passed"].any()
    dates = full.index.get_level_values("date")
    for cut in get_calendar(prices, BENCHMARK)[[270, 333]]:
        past = prices[prices.index.get_level_values("date") <= cut]
        truncated = apply_screen(compute_features(past, BENCHMARK), CFG)
        pd.testing.assert_frame_equal(truncated, full[dates <= cut], check_exact=True)
