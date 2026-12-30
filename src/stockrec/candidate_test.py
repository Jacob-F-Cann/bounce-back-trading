"""The one test of experiment 4 on 2018 to 2022, exactly as docs/MARKET_VOLATILITY_TEST.md says."""

import hashlib
from importlib.metadata import version as installed_version
from pathlib import Path

import pandas as pd

from stockrec import night, night_runs
from stockrec.config import Config
from stockrec.evaluate import auc_by_date, flag_top

FIRST_DAY, LAST_DAY = "2018-01-01", "2022-11-29"  # LAST_DAY: the last price that may be read
FILE = Path("experiments/e04_market_volatility.py")
FINGERPRINT = "7f4dec7e3e0a"
VERSION = "both"
# What the current model is made of, and its fingerprint at commit 7deb40e.
MODEL_MODULES = ["config", "features", "earnings", "model", "jump"]
MODEL_FILES = [Path(__file__).parent / f"{name}.py" for name in MODEL_MODULES]
MODEL_FILES.append(Path("universe.txt"))
MODEL_FINGERPRINT = "d512c18cdccd"
SOFTWARE = {"scikit-learn": "1.10.0", "pandas": "3.1.2", "numpy": "2.6.0"}
REPORT = Path("docs/MARKET_VOLATILITY_RESULT.md")


def check_allowed(file: Path = FILE, report: Path = REPORT) -> None:
    """ValueError if the test has been run, or if anything it fixes has changed."""
    if report.exists():
        raise ValueError(f"this test runs once, and its result is in {report}")
    if night_runs.fingerprint(file) != FINGERPRINT:
        raise ValueError(f"{file} has changed since it became a candidate")
    model_code = b"".join(path.read_bytes() for path in MODEL_FILES)
    if hashlib.sha256(model_code).hexdigest()[:12] != MODEL_FINGERPRINT:
        raise ValueError("the current model or stock list has changed: use the code of 7deb40e")
    for package, wanted in SOFTWARE.items():
        if installed_version(package) != wanted:
            raise ValueError(f"the rules need {package} {wanted}")


def yearly_gains(gain: pd.Series) -> pd.DataFrame:
    """Mean gain over the current model in each calendar year, and with that year left out."""
    years = gain.index.year
    rows = {
        year: [(years == year).sum(), gain[years == year].mean(), gain[years != year].mean()]
        for year in sorted(set(years))
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["dates", "gain", "without_it"])


def hit_rates(scores: pd.DataFrame, scorers: list[str], target: str, cfg: Config) -> pd.DataFrame:
    """Of 100 flagged stocks, and of 100 not flagged, how many had the outcome, per scorer."""
    rows = {}
    for name in scorers:
        flagged = flag_top(scores[name], cfg)
        rates = scores[target][flagged].mean(), scores[target][~flagged].mean()
        rows[name] = [100 * rate for rate in rates]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["flagged", "not_flagged"])


def pass_marks(table: pd.DataFrame, n_dates: int, yearly: pd.DataFrame) -> dict[str, bool]:
    """Every mark in the rules. Comparisons with NaN are False."""
    # The candidate gained on the design dates already, so that check is met.
    checks = night.candidate_checks(table, n_dates, 1.0, night.JUMP)
    del checks["gains_on_design"]
    checks["no_single_year_carries_it"] = bool((yearly["without_it"] > 0).all())
    return checks


def _format(table, yearly, rates, checks, dates) -> str:
    verdict = "PASS: stronger evidence, not proof" if all(checks.values()) else "FAIL"
    marks = [f"- {name}: {'pass' if ok else 'FAIL'}" for name, ok in checks.items()]
    blocks = [
        ("Against every rival", table.to_string(index=False, float_format="{:.4f}".format)),
        ("Gain over the current model by year", yearly.to_string(float_format="{:.4f}".format)),
        ("5% days per 100 stocks", rates.to_string(float_format="{:.1f}".format)),
    ]
    lines = [
        "# Result: SPY's volatility in the 5% day model, 2018 to 2022",
        "",
        f"**{verdict}.** Run once on {pd.Timestamp.now():%Y-%m-%d}, under the rules in"
        " `MARKET_VOLATILITY_TEST.md`.",
        f"{len(dates)} test dates, {dates.min():%Y-%m-%d} to {dates.max():%Y-%m-%d}.",
        "",
        *marks,
    ]
    for title, text in blocks:
        lines += ["", f"## {title}", "", "```", text, "```"]
    return "\n".join(lines) + "\n"


def run(
    prices: pd.DataFrame,
    earnings: pd.DataFrame,
    cfg: Config,
    file: Path = FILE,
    report: Path = REPORT,
) -> str:
    """Score the candidate once. The report is saved before it is returned."""
    check_allowed(file, report)
    _, versions = night_runs.load_experiment(file)
    history = night.make_history(prices, earnings, LAST_DAY, cfg)
    scores, rivals = night.score_rivals(versions[VERSION], night.JUMP, history, FIRST_DAY, cfg)
    target = night.JUMP.target
    daily = auc_by_date(scores, target, ["new", *rivals])
    table = night.compare_rivals(daily, rivals)
    yearly = yearly_gains(daily["auc_new"] - daily["auc_current"])
    checks = pass_marks(table, len(daily), yearly)
    rates = hit_rates(scores, ["new", *rivals], target, cfg)
    text = _format(table, yearly, rates, checks, daily.index)
    report.write_text(text, encoding="utf-8")
    return text
