from pathlib import Path

import pandas as pd
import pytest

from stockrec import candidate_test, cli, night
from stockrec.synthetic import CONFIG, make_earnings, make_prices

COLUMNS = night.RESULT_COLUMNS
RIVALS = ["current", *night.JUMP.rules]


@pytest.fixture
def report(tmp_path, monkeypatch):
    """Any software and model will do, because only made-up data is scored here."""
    monkeypatch.setattr(candidate_test, "SOFTWARE", {})
    monkeypatch.setattr(candidate_test, "MODEL_FILES", [])
    monkeypatch.setattr(candidate_test, "MODEL_FINGERPRINT", "e3b0c44298fc")  # of nothing
    return tmp_path / "result.md"


def test_the_fixed_parts_match_the_rules():
    rules = Path("docs/MARKET_VOLATILITY_TEST.md").read_text(encoding="utf-8")
    assert f"`{candidate_test.FINGERPRINT}`" in rules and f"`{candidate_test.VERSION}`" in rules
    for package, wanted in candidate_test.SOFTWARE.items():
        assert f"{package} {wanted}" in rules
    assert (candidate_test.FIRST_DAY, candidate_test.LAST_DAY) == ("2018-01-01", "2022-11-29")


def test_it_runs_once_on_the_allowed_dates_and_saves_the_report(report, monkeypatch):
    monkeypatch.setattr(candidate_test, "FIRST_DAY", "2024-01-01")
    monkeypatch.setattr(candidate_test, "LAST_DAY", "2026-06-30")
    last_days = []
    make_history = night.make_history

    def spy(prices, earnings, last_day, cfg):
        last_days.append(pd.Timestamp(last_day))
        return make_history(prices, earnings, last_day, cfg)

    monkeypatch.setattr(night, "make_history", spy)
    prices = make_prices("jump", seed=0)
    inputs = prices, make_earnings(prices, 0), CONFIG
    text = candidate_test.run(*inputs, report=report)
    assert text == report.read_text(encoding="utf-8")
    assert max(last_days) == pd.Timestamp("2026-06-30")
    assert "\n2024 " in text and "2023" not in text and all(rival in text for rival in RIVALS)
    with pytest.raises(ValueError, match="this test runs once"):
        candidate_test.run(*inputs, report=report)


def test_it_refuses_when_anything_fixed_has_changed(report, tmp_path, monkeypatch):
    candidate_test.check_allowed(report=report)
    changed = tmp_path / "e04.py"
    changed.write_text(candidate_test.FILE.read_text() + "# tuned\n")
    with pytest.raises(ValueError, match="has changed since it became a candidate"):
        candidate_test.check_allowed(changed, report)
    monkeypatch.setattr(candidate_test, "MODEL_FILES", [changed])
    with pytest.raises(ValueError, match="current model or stock list has changed"):
        candidate_test.check_allowed(report=report)
    monkeypatch.setattr(candidate_test, "MODEL_FILES", [])
    monkeypatch.setattr(candidate_test, "SOFTWARE", {"pandas": "0.1"})
    with pytest.raises(ValueError, match="need pandas 0.1"):
        candidate_test.check_allowed(report=report)


def test_a_gain_carried_by_one_year_fails():
    dates = pd.DatetimeIndex(["2018-01-03", "2019-01-03", "2020-01-03", "2020-01-10"])
    table = pd.DataFrame([[name, 0.84, 0.8, 0.04, 9.0] for name in RIVALS], columns=COLUMNS)
    steady = candidate_test.yearly_gains(pd.Series([0.01, 0.01, 0.01, 0.01], index=dates))
    carried = candidate_test.yearly_gains(pd.Series([-0.01, -0.01, 0.2, 0.2], index=dates))
    assert steady["dates"].tolist() == [1, 1, 2]
    assert all(candidate_test.pass_marks(table, 246, steady).values())
    checks = candidate_test.pass_marks(table, 246, carried)
    assert [name for name, ok in checks.items() if not ok] == ["no_single_year_carries_it"]
    assert not candidate_test.pass_marks(table, 199, steady)["enough_dates"]


def test_rates_compare_the_flagged_fifth_with_the_rest():
    index = pd.MultiIndex.from_product([["2018-01-03"], range(10)], names=["date", "ticker"])
    scores = pd.DataFrame({"new": range(10), "jump": [0] * 8 + [1, 1]}, index=index)
    rates = candidate_test.hit_rates(scores, ["new"], "jump", CONFIG)
    assert rates.loc["new"].tolist() == [100, 0]


def test_the_command_scores_nothing_unless_told_to(monkeypatch, capsys):
    monkeypatch.setattr(candidate_test, "check_allowed", lambda: None)
    monkeypatch.setattr(cli.data, "read_cached_prices", lambda *args: pytest.fail("read prices"))
    assert cli.main(["test-candidate"]) == 0
    assert "Nothing was scored" in capsys.readouterr().out
