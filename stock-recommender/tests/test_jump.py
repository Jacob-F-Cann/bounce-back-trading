from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from stockrec import jump
from stockrec.config import JUMP_FEATURES, Config
from stockrec.features import get_calendar, make_jump_labels
from stockrec.synthetic import BENCHMARK, make_earnings, make_prices

CFG = Config(benchmark=BENCHMARK)
ALL_DATES = replace(CFG, jump_from=CFG.start)  # noise data ends before the default jump_from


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
    assert tested.min() == CFG.min_train and (tested - CFG.min_train).max() % 5 == 0
    assert tested.max() < len(calendar) - CFG.jump_horizon - 1
    starts = range(CFG.min_train, len(calendar), CFG.test_size)
    for start, trained in zip(starts, seen, strict=False):
        assert (trained % 5 == 0).all()
        assert trained.max() + 1 + CFG.jump_horizon < start - CFG.embargo


@pytest.mark.parametrize("seed", [0, 1])
def test_planted_jumps_pass(seed):
    result = run(*prepare("jump", seed), CFG)
    assert result.reliable, result.summary
    assert result.scorer == "model"
    assert result.by_date.index.min() >= pd.Timestamp(CFG.jump_from)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_noise_does_not_pass(seed):
    result = run(*prepare("noise", seed), ALL_DATES)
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


def test_only_dates_from_jump_from_count(planted, report):
    features, labels, calendar = planted
    late = replace(CFG, jump_from="2026-08-01")
    result = run(features, labels, calendar, late)
    assert 0 < result.n_test_dates < CFG.min_test_dates < report.n_test_dates
    assert not result.checks["enough_dates"] and not result.reliable
    empty = run(features, labels, calendar, replace(CFG, jump_from="2030-01-01"))
    assert empty.n_test_dates == 0 and not any(empty.checks.values())
    assert "NOT PROVEN" in jump.format_jump(empty, CFG, "yfinance")


def test_dates_after_jump_to_never_count(planted):
    features, labels, calendar = planted
    oos = jump.predict_jump(features, labels, calendar, CFG)
    dates = oos.index.get_level_values("date").unique()
    last = dates[-10]
    capped = replace(CFG, jump_to=str(last.date()))
    result = jump.evaluate_jump(oos, labels, features, capped)
    assert result.by_date.index.max() == last  # the end date itself counts

    scrambled = oos.copy()  # later scores must not move any number in the report
    later = scrambled.index.get_level_values("date") > last
    scrambled.loc[later, "prob"] = 1 - scrambled.loc[later, "prob"]
    again = jump.evaluate_jump(scrambled, labels, features, capped)
    pd.testing.assert_frame_equal(again.summary, result.summary)

    open_ended = jump.evaluate_jump(oos, labels, features, replace(CFG, jump_to=None))
    assert open_ended.by_date.index.max() == dates[-1]


def test_one_losing_rival_fails_the_gate(planted):
    features, labels, calendar = planted
    oos = jump.predict_jump(features, labels, calendar, CFG)
    same = features.assign(hand3=oos["prob"].reindex(features.index))  # as good as the model
    result = jump.evaluate_jump(oos, labels, same, CFG)
    assert [k for k, v in result.checks.items() if not v] == ["beats_hand3"]


def test_drivers_add_up_to_the_probability(planted):
    features, labels, calendar = planted
    model = jump.fit_today(features, labels, calendar, CFG)
    drivers = jump.explain_jump(model, features, calendar)
    prob = jump.current_jump(features, calendar, CFG, model)["jump_prob"]
    log_odds = drivers.baseline + drivers.contributions.sum(axis=1)
    np.testing.assert_allclose(1 / (1 + np.exp(-log_odds)), prob[log_odds.index], atol=1e-9)
    assert list(drivers.contributions.columns) == list(drivers.ranks.columns) == JUMP_FEATURES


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
