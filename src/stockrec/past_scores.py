"""The models' scores on past test dates, saved so that the app need not refit hundreds of models.

Only scores are saved. Outcomes, metrics and verdicts are always worked out from current prices.
"""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import pandas as pd

FOLDER = "past_scores"
SCORES_FILE = "scores.parquet"
ABOUT_FILE = "about.json"
# A change to any of these files can change a score, so it makes the saved ones unusable.
SCORING_CODE = ("config.py", "features.py", "earnings.py", "model.py", "risk.py", "jump.py")


class PastScores(NamedTuple):
    saved_on: str  # YYYY-MM-DD
    tables: dict[str, pd.DataFrame]  # "report", "risk" and "jump", each in the oos schema


def _code_version() -> str:
    """A fingerprint of the code that produces the scores."""
    here = Path(__file__).parent
    code = "".join((here / name).read_text(encoding="utf-8") for name in SCORING_CODE)
    return hashlib.sha256(code.encode()).hexdigest()


def save(folder: Path, tables: dict[str, pd.DataFrame], tickers: list[str]) -> None:
    """Write the scores, and what they were made from, to `folder`."""
    folder.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, names=["model"]).reset_index().to_parquet(
        folder / SCORES_FILE, index=False, compression="zstd"
    )
    about = {
        "saved_on": f"{pd.Timestamp.now():%Y-%m-%d}",
        "code_version": _code_version(),
        "tickers": sorted(tickers),
    }
    (folder / ABOUT_FILE).write_text(json.dumps(about, indent=1) + "\n", encoding="utf-8")


def load(folder: Path, tickers: list[str]) -> PastScores | None:
    """The saved scores, or None if there are none for this code and these tickers."""
    if not (folder / ABOUT_FILE).exists():
        return None
    about = json.loads((folder / ABOUT_FILE).read_text(encoding="utf-8"))
    if about["code_version"] != _code_version() or about["tickers"] != sorted(tickers):
        return None
    scores = pd.read_parquet(folder / SCORES_FILE)
    scores["date"] = scores["date"].dt.as_unit("ns")
    tables = {
        str(name): rows.drop(columns="model").set_index(["date", "ticker"])
        for name, rows in scores.groupby("model")
    }
    return PastScores(about["saved_on"], tables)
