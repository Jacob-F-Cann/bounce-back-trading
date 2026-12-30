from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import yfinance as yf

from stockrec import cli, data, earnings, news, risk, synthetic
from stockrec.cli import main


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def blocked(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(yf, "download", blocked)
    monkeypatch.setattr(yf, "Ticker", blocked)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def every_date_counts(monkeypatch):
    """The fake "real" prices are too short to have a history before the AI era."""
    monkeypatch.setattr(cli, "Config", lambda: replace(synthetic.CONFIG, benchmark="SPY"))


@pytest.mark.parametrize("mode", ["noise", "signal", "risk", "jump"])
@pytest.mark.parametrize("command", ["evaluate", "recommend"])
def test_synthetic_commands(command, mode, capsys, tmp_path):
    assert main([command, "--synthetic", mode]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC DATA" in out
    assert "VERDICT:" in out
    if command == "recommend":
        assert "Watchlist:" in out and "does not place trades" in out
        assert "risk_flag" in out and "Risk flags come from" in out
        assert ("jump_flag" in out) == ("Jump flags" in out) == (mode == "jump")
    assert not list(tmp_path.iterdir())  # no trials.csv, cache or snapshot


@pytest.mark.parametrize("command", ["evaluate", "recommend", "snapshot-news"])
def test_missing_universe_file(command, capsys):
    assert main([command, "--universe", "missing.txt"]) == 1
    err = capsys.readouterr().err
    assert "missing.txt" in err and len(err.strip().splitlines()) == 1


@pytest.mark.parametrize("mode", ["noise", "signal", "risk"])
def test_synthetic_risk_target(mode, capsys, tmp_path):
    assert main(["evaluate", "--target", "risk", "--synthetic", mode]) == 0
    out = capsys.readouterr().out
    assert out.startswith("SYNTHETIC DATA") and "VERDICT: RISK MODEL" in out
    assert "Window:" not in out
    assert not list(tmp_path.iterdir())


def test_risk_target_rejects_hgb(capsys):
    assert main(["evaluate", "--target", "risk", "--model", "hgb", "--synthetic", "noise"]) == 1
    assert "logit" in capsys.readouterr().err


@pytest.mark.parametrize("target", ["return", "risk"])
def test_to_uses_no_later_price(target, capsys, monkeypatch):
    command = ["evaluate", "--target", target, "--synthetic", "risk", "--to", "2023-12-29"]
    assert main(command) == 0
    clean = capsys.readouterr().out
    assert "Window: from start to 2023-12-29" in clean
    original = synthetic.make_prices

    def corrupted(mode):
        prices = original(mode)
        later = prices.index.get_level_values("date") > pd.Timestamp("2023-12-29")
        noise = np.random.default_rng(0).uniform(0.2, 5.0, (later.sum(), 5))
        prices.loc[later] = prices.loc[later] * noise
        return prices

    monkeypatch.setattr(synthetic, "make_prices", corrupted)
    assert main(command) == 0
    assert capsys.readouterr().out == clean


def test_to_before_all_prices(capsys):
    assert main(["evaluate", "--synthetic", "noise", "--to", "1990-01-01"]) == 1
    assert "1990-01-01" in capsys.readouterr().err


def test_from_drops_only_earlier_test_dates(capsys, monkeypatch):
    seen = []
    original = risk.evaluate_risk

    def recording(oos, *args):
        seen.append(oos)
        return original(oos, *args)

    monkeypatch.setattr(risk, "evaluate_risk", recording)
    command = ["evaluate", "--target", "risk", "--synthetic", "risk"]
    assert main(command) == 0
    assert main([*command, "--from", "2023-01-01"]) == 0
    assert "Window: from 2023-01-01 to end" in capsys.readouterr().out
    full, later = seen
    assert later.index.get_level_values("date").min() >= pd.Timestamp("2023-01-01")
    assert 0 < len(later) < len(full)
    pd.testing.assert_frame_equal(later, full.loc[later.index])


def test_old_trials_file_migrates(every_date_counts, capsys, monkeypatch, tmp_path):
    def fake(tickers, cfg):
        prices = synthetic.make_prices("risk")
        return prices.rename(index={synthetic.BENCHMARK: "SPY"}, level="ticker").sort_index()

    monkeypatch.setattr(data, "load_prices", fake)
    (tmp_path / "universe.txt").write_text("SYN_001\n")
    (tmp_path / "watchlist.txt").write_text("SYN_002\n")
    path = tmp_path / "artifacts" / "trials.csv"
    path.parent.mkdir()
    header = "time,model,horizon,mean_ic,ic_tstat,has_edge"
    old = "2026-01-02 03:04:05+00:00,logit,21,0.031653553901026026,1.60376,False"
    path.write_text(f"{header}\n{old}\n")

    assert main(["evaluate", "--target", "risk", "--from", "2023-01-01"]) == 0
    assert "Trials run so far: 2" in capsys.readouterr().out
    assert main(["evaluate"]) == 0
    assert "Trials run so far: 3" in capsys.readouterr().out

    lines = path.read_text().splitlines()
    assert lines[1].startswith(old + ",return")  # old values are kept as written
    log = pd.read_csv(path)
    assert list(log["target"]) == ["return", "risk", "return"]
    assert log.loc[1, "from"] == "2023-01-01" and pd.isna(log.loc[1, "to"])
    assert log.loc[1, ["auc", "gain_tstat", "reliable"]].notna().all()
    assert log.loc[[0, 2], "auc"].isna().all()
    assert log.loc[2, ["mean_ic", "has_edge"]].notna().all()


@pytest.mark.parametrize("mode, verdict", [("jump", "PASSES"), ("noise", "NOT PROVEN")])
def test_synthetic_jump_target(mode, verdict, capsys, tmp_path):
    assert main(["evaluate", "--target", "jump", "--synthetic", mode]) == 0
    out = capsys.readouterr().out
    assert out.startswith("SYNTHETIC DATA") and f"VERDICT: JUMP MODEL {verdict}" in out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("target, model", [("jump", "logit"), ("risk", "hgb")])
def test_target_rejects_the_other_model(target, model, capsys):
    command = ["evaluate", "--target", target, "--model", model, "--synthetic", "noise"]
    assert main(command) == 1
    assert "supports --model" in capsys.readouterr().err


def real_files(monkeypatch, tmp_path):
    """Fake 'real' data: a jump panel with SPY as benchmark, and its filing dates on disk."""
    prices = synthetic.make_prices("jump")
    renamed = prices.rename(index={synthetic.BENCHMARK: "SPY"}, level="ticker").sort_index()
    monkeypatch.setattr(data, "load_prices", lambda tickers, cfg: renamed)
    (tmp_path / "universe.txt").write_text("SYN_001\n")
    (tmp_path / "watchlist.txt").write_text("SYN_002\n")
    synthetic.make_earnings(prices).to_csv(tmp_path / "earnings.csv", index=False)


def test_real_jump_target_is_logged(every_date_counts, monkeypatch, capsys, tmp_path):
    real_files(monkeypatch, tmp_path)
    assert main(["evaluate", "--target", "jump"]) == 0
    out = capsys.readouterr().out
    assert "SYNTHETIC" not in out and "Trials run so far: 1" in out
    row = pd.read_csv(tmp_path / "artifacts" / "trials.csv").iloc[0]
    assert (row["target"], row["model"], row["horizon"]) == ("jump", "hgb", 5)
    assert row[["auc", "gain_tstat", "reliable"]].notna().all()


def test_real_recommend_shows_the_jump_flag(every_date_counts, monkeypatch, capsys, tmp_path):
    real_files(monkeypatch, tmp_path)
    assert main(["recommend", "--no-news"]) == 0
    out = capsys.readouterr().out
    assert "jump_flag" in out and "come from the jump model" in out
    (tmp_path / "earnings.csv").unlink()
    assert main(["recommend", "--no-news"]) == 0
    assert "jump" not in capsys.readouterr().out.lower()


def test_ai_era_check_uses_only_ai_era_dates(monkeypatch, capsys, tmp_path):
    real_files(monkeypatch, tmp_path)
    assert main(["evaluate", "--target", "risk", "--era", "ai"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("AI-ERA CHECK") and "never counts" in out
    assert pd.read_csv(tmp_path / "artifacts" / "trials.csv").loc[0, "era"] == "ai"
    first = out.split("from ")[2][:10]
    assert "2022-11-30" <= first


def test_headlines_are_collected_once_an_evening(monkeypatch, capsys, tmp_path):
    for name in ("universe.txt", "watchlist.txt"):
        (tmp_path / name).write_text("AAA\nBBB\n")
    found = [synthetic.make_headlines([], pd.Timestamp("2026-01-05"))]
    monkeypatch.setattr(news, "fetch_headlines", lambda tickers: found[0])
    assert main(["snapshot-news", "--if-due"]) == 1  # nothing came back, so it stays due
    assert "no headlines" in capsys.readouterr().err

    found[0] = synthetic.make_headlines(["AAA", "BBB"], pd.Timestamp("2026-01-05"))
    assert main(["snapshot-news", "--if-due"]) == 0
    assert "fetched" in capsys.readouterr().out
    assert main(["snapshot-news", "--if-due"]) == 0
    assert capsys.readouterr().out == ""
    assert main(["snapshot-news"]) == 0
    assert "saved 0 new" in capsys.readouterr().out


def test_the_sealed_test_refuses_to_run_early(monkeypatch, capsys, tmp_path):
    real_files(monkeypatch, tmp_path)
    assert main(["evaluate", "--target", "jump", "--era", "sealed"]) == 1
    assert "sealed until 2027-12-31" in capsys.readouterr().err
    for extra in (["--target", "risk"], ["--target", "jump", "--to", "2027-06-30"]):
        assert main(["evaluate", "--era", "sealed", *extra]) == 1
        assert "--era sealed needs" in capsys.readouterr().err
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("content", [None, "ticker,when\nA,2024-01-01\n"])
def test_jump_target_needs_earnings(content, monkeypatch, capsys, tmp_path):
    real_files(monkeypatch, tmp_path)
    path = tmp_path / "earnings.csv"
    path.unlink() if content is None else path.write_text(content)
    assert main(["evaluate", "--target", "jump"]) == 1
    err = capsys.readouterr().err
    assert ("update-earnings" if content is None else "ticker,date") in err
    assert not (tmp_path / "artifacts").exists()


def test_update_earnings_command(monkeypatch, capsys, tmp_path):
    seen = []

    def fake(tickers):
        seen.extend(tickers)
        return synthetic.make_earnings(synthetic.make_prices("jump", n_tickers=2, n_days=200))

    monkeypatch.setattr(earnings, "update_earnings", fake)
    (tmp_path / "universe.txt").write_text("AAA\nBBB\n")
    (tmp_path / "watchlist.txt").write_text("BBB\nCCC\n")
    assert main(["update-earnings"]) == 0
    assert seen == ["AAA", "BBB"]  # the watchlist adds nothing
    assert "2 tickers" in capsys.readouterr().out


def test_experiment_prints_the_results_and_verdict(monkeypatch, capsys):
    row = ["2026-12-30 23:00", 1, "abc", "validation", "a", 250, "2013-01-02", "2017-12-18"]
    row += ["current", 0.83, 0.82, 0.01, 4.0]
    columns = [*cli.night_runs.COLUMNS, *cli.night.RESULT_COLUMNS]
    checks = {"beats_current": True}
    monkeypatch.setattr(cli.data, "read_tickers", lambda path: ["AAA"])
    monkeypatch.setattr(cli.data, "read_cached_prices", lambda *args: None)
    monkeypatch.setattr(
        cli.night_runs,
        "run",
        lambda *args, **options: (pd.DataFrame([row], columns=columns), checks),
    )
    command = ["experiment", "e01.py", "--period", "validation", "--version", "a"]
    assert cli.main(command) == 0
    assert "CANDIDATE for a daytime test, not proven" in capsys.readouterr().out
    checks["beats_current"] = False
    assert cli.main(command) == 0
    assert "VERDICT: NO GAIN" in capsys.readouterr().out
