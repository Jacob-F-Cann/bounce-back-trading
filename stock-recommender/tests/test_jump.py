from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stockrec import jump
from stockrec.config import JUMP_FEATURES
from stockrec.evaluate import in_ai_era
from stockrec.features import get_calendar, make_jump_labels
from stockrec.model import rank_features
from stockrec.synthetic import BENCHMARK, CONFIG, make_earnings, make_prices

CFG = CONFIG


def prepare(mode, seed):
    prices = make_prices(mode, seed=seed)
    features = jump.jump_features(prices, make_earnings(prices, seed), CFG)
    labels = make_jump_labels(prices, BENCHMARK, CFG.jump_horizon, CFG.jump_size)
    return features, labels, get_calendar(prices, BENCHMARK)


def run(features, labels, calendar, cfg):
    oos = jump.predict_jump(features, labels, calendar, cfg)
    return jump.evaluate_jump(oos, labels, features, cfg)


@pytest.fixture(scope="module")
def planted():
    return prepare("jump", 0)


@pytest.fixture(scope="module")
def report(planted):
    return run(*planted, CFG)


def panel(closes):
    calendar = pd.bdate_range("2022-01-03", periods=len(closes)).as_unit("ns")
    index = pd.MultiIndex.from_product([calendar, ["AAA", BENCHMARK]], names=["date", "ticker"])
    values = np.ravel(np.column_stack([closes, np.full(len(closes), 100.0)]))
    frame = {k: values for k in ("open", "high", "low", "close")}
    return pd.DataFrame(frame | {"volume": 1e6}, index=index), calendar


def test_label_by_hand():
    closes = np.full(20, 100.0)
    closes[10:] = 93.0  # one 7% fall, at position 10
    label = make_jump_labels(panel(closes)[0], BENCHMARK, 5, 0.05)["jump"].to_numpy()
    assert np.flatnonzero(label == 1).tolist() == [4, 5, 6, 7, 8]  # closes t+2 ... t+6
    assert np.isnan(label[-6:]).all() and not np.isnan(label[:-6]).any()
    up = closes.copy()
    up[10:] = 104.9  # under 5%
    assert (make_jump_labels(panel(up)[0], BENCHMARK, 5, 0.05)["jump"].iloc[:14] == 0).all()


def test_features_by_hand():
    closes = 100 * np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, 400))
    prices, calendar = panel(closes)
    filed = pd.DataFrame({"ticker": "AAA", "date": calendar[[40, 103, 366]]})
    out = jump.jump_features(prices, filed, CFG).xs("AAA", level="ticker")
    returns = pd.Series(closes).pct_change()
    t = 350  # 354 is a year after position 103
    row = out.iloc[t]
    assert row["max5"] == pytest.approx(returns[t - 4 : t + 1].abs().max() / returns[288:351].std())
    assert row["due5"] == 1 and out["due5"].iloc[320] == 0
    assert row["due5size"] == pytest.approx(row["esize"] / row["vol_63"])
    assert row["hand2"] == pytest.approx(2 * row["vol_63"])
    assert row["hand3"] == pytest.approx(3 * row["vol_63"])
    assert row["hand_max"] == pytest.approx(max(2.5 * row["vol_63"] / 252**0.5, row["esize"]))


@pytest.mark.parametrize("cut", [500, 901])
def test_no_look_ahead(planted, cut):
    features, _, calendar = planted
    prices = make_prices("jump", seed=0)
    filed = make_earnings(prices, 0)
    early = prices[prices.index.get_level_values("date") <= calendar[cut]]
    past = features.index.get_level_values("date") <= calendar[cut]
    shortened = jump.jump_features(early, filed[filed["date"] <= calendar[cut]], CFG)
    pd.testing.assert_frame_equal(shortened, features[past])
    later = prices.index.get_level_values("date") > calendar[cut]
    changed = prices.copy()
    changed.loc[later, ["open", "high", "low", "close"]] *= 1.7
    moved = filed.assign(date=filed["date"].where(filed["date"] <= calendar[cut], calendar[-1]))
    pd.testing.assert_frame_equal(jump.jump_features(changed, moved, CFG)[past], features[past])


def test_training_rows_are_fully_observed(planted, monkeypatch):
    features, labels, calendar = planted
    seen, original = [], jump._fit

    def recording(X, y):
        seen.append(calendar.get_indexer(X.index.get_level_values("date")))
        return original(X, y)

    monkeypatch.setattr(jump, "_fit", recording)
    oos = jump.predict_jump(features, labels, calendar, CFG)
    tested = calendar.get_indexer(oos.index.get_level_values("date"))
    complete = features[JUMP_FEATURES].dropna().index.get_level_values("date").min()
    first = calendar.get_loc(complete) + CFG.min_train
    assert tested.min() == first and ((tested - first) % 5 == 0).all()
    assert tested.max() < len(calendar) - CFG.jump_horizon - 1
    starts = range(first, len(calendar), CFG.test_size)
    for start, trained in zip(starts, seen, strict=False):
        assert (trained % 5 == 0).all()
        assert trained.max() + 1 + CFG.jump_horizon < start - CFG.embargo


@pytest.mark.parametrize("seed", [0, 1])
def test_planted_jumps_pass(seed):
    result = run(*prepare("jump", seed), CFG)
    assert result.reliable, result.summary
    assert result.scorer == "model"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_noise_does_not_pass(seed):
    result = run(*prepare("noise", seed), CFG)
    assert result.n_test_dates >= CFG.min_test_dates and not result.reliable
    assert result.scorer == "hand2"


def test_report_schema_and_text(report):
    assert list(report.summary.index) == ["model", "vol_63", "hand2", "hand3", "hand_max"]
    assert list(report.summary.columns) == jump.METRICS
    assert list(report.checks) == ["enough_dates"] + [f"beats_{r}" for r in jump.RULES]
    assert len(report.by_date) == report.n_test_dates
    model = report.summary.loc["model"]
    assert model["hit_rate"] > report.chance > model["rest_rate"]
    text = jump.format_jump(report, CFG, "synthetic", n_trials=2)
    assert text.startswith("SYNTHETIC DATA") and "VERDICT: JUMP MODEL PASSES" in text
    assert f"{100 * model['hit_rate']:.0f} in 100 had a 5% day" in text
    assert "Trials run so far: 2" in text and "nothing about direction" in text


def test_too_few_dates_fail(planted):
    features, labels, calendar = planted
    oos = jump.predict_jump(features, labels, calendar, CFG)
    dates = oos.index.get_level_values("date")
    few = jump.evaluate_jump(oos[dates >= dates.unique()[-10]], labels, features, CFG)
    assert few.n_test_dates == 10
    assert not few.checks["enough_dates"] and not few.reliable
    empty = jump.evaluate_jump(oos.iloc[:0], labels, features, CFG)
    assert empty.n_test_dates == 0 and not any(empty.checks.values())
    assert "NOT PROVEN" in jump.format_jump(empty, CFG, "yfinance")


def test_ai_era_outcomes_never_reach_the_gate_or_the_model(planted):
    features, labels, calendar = planted
    era = calendar[1200]
    cfg = replace(CFG, ai_era_from=str(era.date()))
    recent = labels.index.get_level_values("date") >= calendar[1200 - CFG.jump_horizon - 1]
    flipped = labels.assign(jump=labels["jump"].where(~recent, 1 - labels["jump"]))

    def gate(outcomes):
        oos = jump.predict_jump(features, outcomes, calendar, cfg)
        counted = oos[~in_ai_era(oos, cfg)]
        assert 0 < len(counted) < len(oos)
        return oos, jump.evaluate_jump(counted, outcomes, features, cfg)

    (oos, report), (again, same) = gate(labels), gate(flipped)
    pd.testing.assert_frame_equal(oos, again)
    pd.testing.assert_frame_equal(report.summary, same.summary)
    X = rank_features(features.loc[[calendar[-1]]], JUMP_FEATURES)
    before, after = (jump.fit_today(features, y, calendar, cfg) for y in (labels, flipped))
    np.testing.assert_array_equal(before.predict_proba(X), after.predict_proba(X))


def test_sealed_dates_are_scored_only_by_the_final_run(planted):
    features, labels, calendar = planted
    first, last = calendar[1300], calendar[1450]
    era = replace(CFG, ai_era_from=str(calendar[1200].date()))
    cfg = replace(era, sealed=(str(first.date()), str(last.date())))
    assert jump.predict_jump(features, labels, calendar, cfg).index[-1][0] < first

    final = jump.predict_sealed(features, labels, calendar, cfg)
    dates = final.index.get_level_values("date")
    assert first <= dates.min() and dates.max() <= last and dates.nunique() == 31
    unsealed = jump.predict_jump(features, labels, calendar, era)
    pd.testing.assert_frame_equal(final, unsealed.loc[final.index])

    # The last outcome is known six trading days after the last sealed date.
    jump.predict_sealed(features, labels, calendar[: 1451 + 6], cfg)
    with pytest.raises(ValueError, match="later trading days"):
        jump.predict_sealed(features, labels, calendar[: 1451 + 5], cfg)
    with pytest.raises(ValueError, match="no sealed test"):
        jump.predict_sealed(features, labels, calendar, CFG)


def test_one_losing_rival_fails_the_gate(planted):
    features, labels, calendar = planted
    oos = jump.predict_jump(features, labels, calendar, CFG)
    same = features.assign(hand3=oos["prob"].reindex(features.index))  # as good as the model
    result = jump.evaluate_jump(oos, labels, same, CFG)
    assert [k for k, v in result.checks.items() if not v] == ["beats_hand3"]


def test_current_jump_with_model_and_fallback(planted):
    features, labels, calendar = planted
    model = jump.fit_today(features, labels, calendar, CFG)
    now = jump.current_jump(features, calendar, CFG, model)
    assert now.index.name == "ticker" and list(now.columns) == ["jump_prob", "jump_flag"]
    assert now["jump_flag"].sum() == 8
    flagged = now["jump_flag"].astype(bool)
    assert now.loc[flagged, "jump_prob"].min() > now.loc[~flagged, "jump_prob"].max()

    holed = features.copy()
    holed.loc[(calendar[-1], "SYN_001"), JUMP_FEATURES[4]] = np.nan  # no earnings history
    rule = jump.current_jump(holed, calendar, CFG, None)
    assert rule["jump_prob"].isna().all() and rule.loc["SYN_001", "jump_flag"] is pd.NA
    hand = holed.loc[calendar[-1], "hand2"].drop("SYN_001")
    assert rule["jump_flag"].drop("SYN_001").to_dict() == (hand.rank(pct=True) > 0.8).to_dict()
