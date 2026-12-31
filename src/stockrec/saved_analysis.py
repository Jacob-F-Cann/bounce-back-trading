"""Keeps the last analysis on this computer, so that a restarted app need not repeat it.

The file is a pickle, which can run code when it is read. It is only ever written and read in the
git-ignored data folder, never shared.
"""

import pickle
import platform
from pathlib import Path

import pandas as pd
import sklearn

from stockrec import database
from stockrec.config import Config
from stockrec.past_scores import PastScores
from stockrec.recommend import Analysis


def key_for(
    prices: pd.DataFrame, earnings: pd.DataFrame | None, past: PastScores | None, cfg: Config
) -> str:
    """Changes with the data, the settings, any code of this package, or the libraries."""
    tables = [prices, *(past.tables.values() if past else [])]
    if earnings is not None:
        tables.append(earnings)
    libraries = [platform.python_version(), pd.__version__, sklearn.__version__]
    return database.fingerprint(
        database.code_version(), repr(cfg), *libraries, *(database.frame_hash(t) for t in tables)
    )


def save(path: Path, key: str, analysis: Analysis) -> None:
    """Replace the file. A half-written one is never left behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    unfinished.write_bytes(key.encode() + pickle.dumps(analysis))
    unfinished.replace(path)


def load(path: Path, key: str) -> Analysis | None:
    """The saved analysis, or None if there is none for this key."""
    if not path.exists():
        return None
    with path.open("rb") as file:
        if file.read(len(key)) != key.encode():
            return None
        return pickle.load(file)
