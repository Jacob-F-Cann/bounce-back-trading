"""SQLite helpers for the app's database."""

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from stockrec import schema
from stockrec.config import Config

WAIT_SECONDS = 30  # how long to wait while another program is writing


@contextmanager
def connect(
    path: str | Path, tables: str = schema.SCHEMA, version: int = schema.VERSION
) -> Iterator[sqlite3.Connection]:
    """Open a database, creating its tables if needed. Everything is saved, or nothing is."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=WAIT_SECONDS)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        found = conn.execute("PRAGMA user_version").fetchone()[0]
        if found == 0:
            conn.executescript(f"{tables}\nPRAGMA user_version = {version};")
        elif found != version:
            raise ValueError(
                f"{path.name} has table layout {found}, but this code needs {version}. "
                "Rename the old file to keep it; a new one will be created."
            )
        with conn:
            conn.execute("BEGIN IMMEDIATE")  # one writer at a time, from the first read on
            yield conn


def insert(conn: sqlite3.Connection, table: str, rows: pd.DataFrame, replace: bool = False) -> None:
    """Add a frame whose column names are the table's. `replace` overwrites rows with its keys."""
    verb = "REPLACE" if replace else "INSERT"
    names = ", ".join(rows.columns)
    marks = ", ".join("?" * len(rows.columns))
    values = pd.DataFrame({name: _plain(rows[name]) for name in rows.columns})
    conn.executemany(
        f"{verb} INTO {table} ({names}) VALUES ({marks})",
        values.itertuples(index=False, name=None),
    )


def insert_one(conn: sqlite3.Connection, table: str, row: dict) -> int:
    """Add one row and return its id."""
    names, marks = ", ".join(row), ", ".join("?" * len(row))
    cursor = conn.execute(f"INSERT INTO {table} ({names}) VALUES ({marks})", tuple(row.values()))
    return int(cursor.lastrowid)


def _plain(column: pd.Series) -> pd.Series:
    """Values SQLite can store: dates as YYYY-MM-DD, true and false as 1 and 0, gaps as NULL."""
    if pd.api.types.is_datetime64_any_dtype(column):
        column = column.dt.strftime("%Y-%m-%d")
    elif pd.api.types.is_bool_dtype(column):
        column = column.astype("Int64")
    return column.astype(object).where(column.notna(), None)


def now() -> str:
    """The time in UTC, to the second."""
    return pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M:%S")


def settings_text(cfg: Config) -> str:
    return json.dumps(asdict(cfg), sort_keys=True)


def frame_hash(frame: pd.DataFrame) -> str:
    """A hash of a frame's values and index."""
    return hashlib.sha256(pd.util.hash_pandas_object(frame).to_numpy().tobytes()).hexdigest()


def code_version() -> str:
    """A hash of this package's source, because changed code can change results."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def fingerprint(*parts: str) -> str:
    """One short hash of several texts."""
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]
