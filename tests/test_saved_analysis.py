from dataclasses import replace

import pandas as pd
import pytest

from stockrec import saved_analysis
from stockrec.explain import explain
from stockrec.past_scores import PastScores
from stockrec.recommend import analyse
from stockrec.synthetic import CONFIG, make_earnings, make_prices


@pytest.fixture(scope="module")
def market():
    prices = make_prices("jump")
    return prices, make_earnings(prices)


def test_what_is_read_back_equals_what_was_saved(market, tmp_path):
    prices, earnings = market
    analysis = analyse(prices, CONFIG, "synthetic", earnings)
    path = tmp_path / "new" / "analysis.pickle"
    saved_analysis.save(path, "key", analysis)
    back = saved_analysis.load(path, "key")
    for name in ("features", "screen", "today_risk", "today_jump"):
        pd.testing.assert_frame_equal(getattr(back, name), getattr(analysis, name))
    pd.testing.assert_frame_equal(back.jump.summary, analysis.jump.summary)
    was, now = (explain(each.explainable["jump"]) for each in (analysis, back))
    pd.testing.assert_frame_equal(now.today.values, was.today.values)
    assert [file.name for file in path.parent.iterdir()] == [path.name]


def test_another_key_or_no_file_gives_nothing(tmp_path):
    path = tmp_path / "analysis.pickle"
    assert saved_analysis.load(path, "key") is None
    saved_analysis.save(path, "key", None)
    assert saved_analysis.load(path, "yek") is None


def test_the_key_changes_with_everything_that_matters(market, monkeypatch):
    prices, earnings = market
    past = PastScores("2026-01-01", {"risk": prices[["close"]]})
    dearer = prices.assign(close=prices["close"] * 1.01)
    keys = [
        saved_analysis.key_for(prices, earnings, past, CONFIG),
        saved_analysis.key_for(dearer, earnings, past, CONFIG),
        saved_analysis.key_for(prices, earnings.iloc[1:], past, CONFIG),
        saved_analysis.key_for(prices, None, past, CONFIG),
        saved_analysis.key_for(prices, earnings, None, CONFIG),
        saved_analysis.key_for(prices, earnings, past, replace(CONFIG, horizon=5)),
    ]
    assert saved_analysis.key_for(prices, earnings, past, CONFIG) == keys[0]
    monkeypatch.setattr(saved_analysis.database, "code_version", lambda: "changed")
    keys.append(saved_analysis.key_for(prices, earnings, past, CONFIG))
    assert len(set(keys)) == len(keys)
