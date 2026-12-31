"""Runs an experiment file under docs/NIGHT_RULES.md, and keeps every result.

Each experiment gets one design run and one validation run. Its file may not change in between,
except to fix a bug before any validation score: then the design run is repeated, once.
"""

import hashlib
import runpy
from pathlib import Path

import pandas as pd

from stockrec import night
from stockrec.config import Config

RESULTS = Path("docs/night_results.csv")
QUESTIONS = {
    **dict.fromkeys([1, 2, 3, 4, 5, 9, 10, 11, 12, 15], night.JUMP),
    **dict.fromkeys([6, 7, 8, 13, 14], night.RISK),
}
FIRST_ADDED = 9  # experiments added after the first results face a higher mark
MIN_TSTAT_ADDED = 3.5
MAX_VERSIONS = 3
COLUMNS = ["time", "experiment", "code", "period", "version", "n_dates", "first", "last"]


def load_experiment(path: Path) -> tuple[int, dict[str, night.Version]]:
    """NUMBER and VERSIONS from an experiment file. ValueError if the rules do not allow them."""
    module = runpy.run_path(str(path))
    if "NUMBER" not in module or "VERSIONS" not in module:
        raise ValueError(f"{path}: needs NUMBER and VERSIONS")
    number, versions = module["NUMBER"], module["VERSIONS"]
    if number not in QUESTIONS:
        raise ValueError(f"experiment {number} is not listed in the rules")
    if not 1 <= len(versions) <= MAX_VERSIONS:
        raise ValueError(f"an experiment has 1 to {MAX_VERSIONS} versions, not {len(versions)}")
    return number, versions


def fingerprint(path: Path) -> str:
    """Changes whenever the experiment file does."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def read_results(path: Path = RESULTS) -> pd.DataFrame:
    """Every result so far; empty if there are none."""
    if not path.exists():
        return pd.DataFrame(columns=[*COLUMNS, *night.RESULT_COLUMNS])
    return pd.read_csv(path, dtype={"code": "str"})


def _check_repeat(design: pd.DataFrame, number: int, code: str, names: list[str]) -> None:
    """ValueError unless this is the one repeat of a design run, after a fix to the file."""
    if design.empty:
        raise ValueError(f"experiment {number} has no design run to repeat")
    if design["code"].nunique() > 1:
        raise ValueError(f"experiment {number} has had its one repeat")
    if code in set(design["code"]):
        raise ValueError("the experiment file has not changed, so there is nothing to repeat")
    if set(design["version"]) != set(names):
        raise ValueError("a repeat must score the same versions")


def versions_to_run(
    results: pd.DataFrame,
    number: int,
    code: str,
    period: str,
    names: list[str],
    chosen: str | None,
    repeat: bool = False,
) -> list[str]:
    """The versions this run may score. ValueError if the rules do not allow the run."""
    past = results[results["experiment"] == number]
    if (past["period"] == "validation").any():
        raise ValueError(f"experiment {number} is finished: its validation dates were scored")
    design = past[past["period"] == "design"]
    if period == "design":
        if chosen is not None:
            raise ValueError("a design run scores every version, so it takes no --version")
        if repeat:
            _check_repeat(design, number, code, names)
        elif len(design):
            raise ValueError(f"experiment {number} has had its design run")
        return names
    if repeat:
        raise ValueError("only a design run can be repeated")
    if design.empty:
        raise ValueError(f"experiment {number} needs its design run first")
    if design["code"].iloc[-1] != code:
        raise ValueError("the experiment file has changed since its design run")
    if chosen not in names:
        raise ValueError(f"--version must be one of: {', '.join(names)}")
    return [chosen]


def run(
    path: Path,
    period: str,
    chosen: str | None,
    prices: pd.DataFrame,
    earnings: pd.DataFrame,
    cfg: Config,
    results_file: Path = RESULTS,
    repeat: bool = False,
) -> tuple[pd.DataFrame, dict[str, bool] | None]:
    """Score the experiment, save the results, and return them with the checks of a validation."""
    number, versions = load_experiment(path)
    code = fingerprint(path)
    past = read_results(results_file)
    names = versions_to_run(past, number, code, period, list(versions), chosen, repeat)
    question = QUESTIONS[number]
    since, last_day = night.PERIODS[period]
    history = night.make_history(prices, earnings, last_day, cfg)
    tables = []
    for name in names:
        table, dates = night.compare(versions[name], question, history, since, cfg)
        about = [f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M}", number, code, period, name]
        about += [len(dates), f"{dates.min():%Y-%m-%d}", f"{dates.max():%Y-%m-%d}"]
        for column, value in reversed(list(zip(COLUMNS, about, strict=True))):
            table.insert(0, column, value)
        tables.append(table)
    new = pd.concat(tables, ignore_index=True)
    # Saved before anything is shown, so that no result can be seen and left out.
    everything = new if past.empty else pd.concat([past, new], ignore_index=True)
    everything.to_csv(results_file, index=False, float_format="%.6g")
    if period == "design":
        return new, None
    seen = past[(past["experiment"] == number) & (past["version"] == chosen)]
    seen = seen[seen["code"] == code]  # a repeat replaces the design run before the fix
    design_gain = seen.set_index("rival").loc["current", "gain"]
    min_tstat = MIN_TSTAT_ADDED if number >= FIRST_ADDED else night.MIN_TSTAT
    n_dates = new["n_dates"].iloc[0]
    checks = night.candidate_checks(new, n_dates, design_gain, question, min_tstat)
    return new, checks
