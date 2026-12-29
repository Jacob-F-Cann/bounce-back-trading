import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from stockrec.diagnostics import calibration, said_and_happened, threshold_sweep


def scores(n_dates=40, n_names=100, seed=0):
    """`good` predicts the outcome, `blind` does not. `good` is also a true probability."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-01", periods=n_dates)
    names = [f"S{i:03d}" for i in range(n_names)]
    index = pd.MultiIndex.from_product([dates, names], names=["date", "ticker"])
    good = rng.uniform(0, 1, len(index))
    hit = (rng.uniform(0, 1, len(index)) < good).astype(float)
    return pd.DataFrame({"good": good, "blind": rng.normal(size=len(index)), "hit": hit}, index)


def test_sweep_by_hand():
    index = pd.MultiIndex.from_product([["d"], list("abcd")], names=["date", "ticker"])
    data = pd.DataFrame({"s": [4.0, 3.0, 2.0, 1.0], "hit": [1.0, 0.0, 1.0, 0.0]}, index)
    sweep = threshold_sweep(data, "hit", ["s"]).loc["s"]
    assert sweep.loc[0.01].tolist() == [1.0, 0.5, 0.0]  # the best name is always flagged
    assert sweep.loc[0.25].tolist() == [1.0, 0.5, 0.0]
    assert sweep.loc[0.5].tolist() == [0.5, 0.5, 0.5]
    assert sweep.loc[1.0].tolist() == [0.5, 1.0, 1.0]


def test_sweep_area_matches_auc():
    data = scores()
    sweep = threshold_sweep(data, "hit", ["good", "blind"])
    ranks = data.groupby(level="date")[["good", "blind"]].rank(pct=True)
    for name in ("good", "blind"):
        curve = sweep.loc[name]
        area = np.trapezoid(np.r_[0, curve["recall"]], np.r_[0, curve["false_alarms"]])
        assert area == pytest.approx(roc_auc_score(data["hit"], ranks[name]), abs=0.002)


def test_sweep_needs_both_outcomes():
    assert threshold_sweep(scores().assign(hit=1.0), "hit", ["good"]).empty
    assert threshold_sweep(scores().iloc[:0], "hit", ["good"]).empty


def test_calibration():
    data = scores()
    table = calibration(data["good"], data["hit"])
    assert list(table.index) == list(range(10)) and table["n"].sum() == len(data)
    assert (table["predicted"] - table["observed"]).abs().max() < 0.08
    few = calibration(data["good"].iloc[:20], data["hit"].iloc[:20])
    assert few.empty


def test_said_and_happened_by_group():
    prob = pd.Series([0.2] * 40 + [0.6] * 40 + [0.9] * 5)
    outcome = pd.Series([0.0, 1.0] * 20 + [1.0] * 45)
    position = prob.index.to_series()
    groups = {"low": position < 40, "high": position.between(40, 79), "few": position >= 80}
    table = said_and_happened(prob, outcome, groups)
    assert list(table.index) == ["low", "high"]  # too few rows say nothing
    assert table["n"].tolist() == [40, 40]
    np.testing.assert_allclose(table[["predicted", "observed"]], [[0.2, 0.5], [0.6, 1.0]])
