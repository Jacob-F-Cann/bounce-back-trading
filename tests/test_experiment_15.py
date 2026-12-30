import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from experiments import e15_earnings_releases as e15
from stockrec import night
from stockrec.synthetic import CONFIG, make_earnings, make_prices


def test_a_release_counts_from_the_next_trading_day():
    calendar = pd.bdate_range("2017-01-02", periods=10)
    dates = pd.to_datetime(["2017-01-04", "2017-01-07", "2017-01-10", "2017-01-13"])
    releases = pd.DataFrame({"ticker": ["A", "A", "B", "A"], "date": dates})
    table = e15.last_release(releases, calendar)
    assert table["A"].tolist() == [-1, -1, -1, 0, 0, 1, 1, 1, 1, 1]  # the last is known too late
    assert table["B"].tolist() == [-1] * 7 + [2] * 3


def test_every_version_scores_made_up_data_without_looking_ahead(monkeypatch):
    prices = make_prices("jump", seed=0)
    earnings = make_earnings(prices, 0)
    releases = earnings[["ticker", "date"]].reset_index(drop=True)
    numbers = np.random.default_rng(0).normal(size=(len(releases), 8)).astype("float32")
    monkeypatch.setattr(e15, "vectors", lambda: (releases, numbers))
    monkeypatch.setattr(e15, "SEEDS", range(1))
    monkeypatch.setattr(e15, "PASSES", 1)
    last = prices.index.get_level_values("date").max()
    history = night.make_history(prices, earnings, last, CONFIG)
    assert (e15.release_rows(history)["release"] >= 0).any()
    for version in e15.VERSIONS.values():
        table, dates = night.compare(version, night.JUMP, history, None, CONFIG)
        assert len(dates) and table["auc_new"].between(0, 1).all()
