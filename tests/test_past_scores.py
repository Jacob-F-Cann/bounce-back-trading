from dataclasses import fields, replace
from pathlib import Path

import pandas as pd
import pytest

from stockrec import jump, model, past_scores, recommend
from stockrec.data import read_tickers
from stockrec.explain import Explainable, explain
from stockrec.synthetic import CONFIG, make_earnings, make_prices

ROOT = Path(__file__).parents[1]
CFG = replace(CONFIG, ai_era_from="2025-09-01")  # the synthetic prices run past this date
TICKERS = ["AAA", "BBB"]


@pytest.fixture(scope="module")
def made():
    """(prices, filing dates, scores of every past test)."""
    prices = make_prices("jump")
    filed = make_earnings(prices)
    return prices, filed, recommend.score_past(prices, CFG, filed)


def assert_same(left, right):
    """Equality of nested results, down to the last digit."""
    if isinstance(left, pd.DataFrame):
        pd.testing.assert_frame_equal(left, right, check_exact=True)
    elif isinstance(left, pd.Series):
        pd.testing.assert_series_equal(left, right, check_exact=True)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_same(left[key], right[key])
    elif isinstance(left, Explainable):  # fitted models have no ==, so compare what they say
        assert_same(explain(left), explain(right))
    elif isinstance(left, tuple):
        for a, b in zip(left, right, strict=True):
            assert_same(a, b)
    elif hasattr(left, "__dataclass_fields__"):
        for field in fields(left):
            assert_same(getattr(left, field.name), getattr(right, field.name))
    else:
        assert left == right


def test_saved_scores_give_the_same_analysis_with_fewer_fits(made, tmp_path, monkeypatch):
    prices, filed, tables = made
    past_scores.save(tmp_path, tables, TICKERS)
    past = past_scores.load(tmp_path, TICKERS)
    full = recommend.analyse(prices, CFG, "synthetic", filed)

    fits = []
    for module in (model, jump):
        original = module._fit
        monkeypatch.setattr(
            module, "_fit", lambda *args, fit=original: fits.append(1) or fit(*args)
        )
    quick = recommend.analyse(prices, CFG, "synthetic", filed, past)
    assert_same(full, quick)
    assert full.ai_era.keys() == {"report", "risk", "jump"}
    assert len(fits) == 4  # the AI-era block of each model, and today's 5% day model


def test_only_dates_before_the_ai_era_are_saved(made):
    for table in made[2].values():
        assert len(table) and list(table.columns) == ["prob", "fold"]
        assert table.index.get_level_values("date").max() < pd.Timestamp(CFG.ai_era_from)


def test_scores_for_other_code_or_tickers_are_not_used(made, tmp_path, monkeypatch):
    assert past_scores.load(tmp_path, TICKERS) is None  # nothing saved yet
    past_scores.save(tmp_path, made[2], TICKERS)
    assert past_scores.load(tmp_path, TICKERS[::-1]) is not None  # order does not matter
    assert past_scores.load(tmp_path, [*TICKERS, "CCC"]) is None
    monkeypatch.setattr(past_scores, "_code_version", lambda: "changed")
    assert past_scores.load(tmp_path, TICKERS) is None


def test_the_saved_scores_in_the_repository_are_current():
    universe = read_tickers(ROOT / "universe.txt")
    past = past_scores.load(ROOT / past_scores.FOLDER, universe)
    assert past is not None, "scoring code or universe.txt changed: run stockrec save-scores"
    assert past.tables.keys() == {"report", "risk", "jump"}
