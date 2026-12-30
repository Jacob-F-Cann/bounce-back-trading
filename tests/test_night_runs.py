import pytest

from stockrec import night, night_runs
from stockrec.synthetic import CONFIG as CFG
from stockrec.synthetic import make_earnings, make_prices

EXPERIMENT = """
from stockrec.night import Version

NUMBER = {number}


def by_volatility(X_train, y_train, X_test):
    return X_test["vol_63"]


VERSIONS = {{name: Version(by_volatility) for name in {names}}}
"""


def write(path, number=6, names=("a", "b")):
    path.write_text(EXPERIMENT.format(number=number, names=names))
    return path


@pytest.fixture
def run(tmp_path, monkeypatch):
    prices = make_prices("jump", seed=0)
    days = prices.index.get_level_values("date").unique().sort_values()
    split, end = f"{days[800]:%Y-%m-%d}", f"{days[-1]:%Y-%m-%d}"
    monkeypatch.setattr(night, "PERIODS", {"design": (None, split), "validation": (split, end)})
    path, results = write(tmp_path / "e06.py"), tmp_path / "results.csv"

    def go(period, chosen=None):
        earnings = make_earnings(prices, 0)
        return night_runs.run(path, period, chosen, prices, earnings, CFG, results)

    go.path, go.results, go.split = path, results, split
    return go


def test_one_design_run_then_one_validation(run):
    with pytest.raises(ValueError, match="needs its design run first"):
        run("validation", "a")
    table, checks = run("design")
    assert checks is None and set(table["version"]) == {"a", "b"}
    assert table["last"].max() <= run.split
    with pytest.raises(ValueError, match="has had its design run"):
        run("design")
    with pytest.raises(ValueError, match="--version must be one of: a, b"):
        run("validation", "c")
    table, checks = run("validation", "b")
    assert set(table["version"]) == {"b"} and table["first"].min() >= run.split
    assert not all(checks.values())
    saved = night_runs.read_results(run.results)
    assert saved.groupby("period")["version"].nunique().to_dict() == {"design": 2, "validation": 1}
    for period, chosen in (("validation", "a"), ("design", None)):
        with pytest.raises(ValueError, match="experiment 6 is finished"):
            run(period, chosen)


def test_the_file_may_not_change_after_the_design_run(run):
    run("design")
    run.path.write_text(run.path.read_text() + "# tuned\n")
    with pytest.raises(ValueError, match="has changed since its design run"):
        run("validation", "a")


def test_only_listed_experiments_with_up_to_three_versions(tmp_path):
    path = tmp_path / "e.py"
    assert night_runs.load_experiment(write(path))[0] == 6
    with pytest.raises(ValueError, match="not one of the eight"):
        night_runs.load_experiment(write(path, number=9))
    with pytest.raises(ValueError, match="1 to 3 versions, not 4"):
        night_runs.load_experiment(write(path, names=("a", "b", "c", "d")))
    path.write_text("x = 1")
    with pytest.raises(ValueError, match="needs NUMBER and VERSIONS"):
        night_runs.load_experiment(path)
    assert night_runs.QUESTIONS[5] is night.JUMP and night_runs.QUESTIONS[6] is night.RISK
