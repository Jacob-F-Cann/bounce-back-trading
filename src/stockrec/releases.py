"""Earnings press releases, attached to the SEC filings that announce results."""

import html
import logging
import re
import urllib.error
from pathlib import Path

import numpy as np
import pandas as pd

from stockrec import finbert, sec
from stockrec.earnings import FIRST_FILING

log = logging.getLogger(__name__)

FOLDER = "data/releases"
COLUMNS = ["ticker", "date", "accepted", "accession", "text"]
PIECES = 3  # of each release that FinBERT reads


def release_text(filing: str) -> str:
    """The words of a filing's first press release (exhibit 99), without markup; "" if none."""
    exhibit = re.search(r"<DOCUMENT>\s*<TYPE>EX-99.*?<TEXT>(.*?)</TEXT>", filing, re.DOTALL)
    if exhibit is None:
        return ""
    page = re.sub(r"(?is)<(style|script)\b.*?</\1>", " ", exhibit.group(1))
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page)).split())


def _results_filings(cik: int, before: str) -> pd.DataFrame:
    """The 8-K filings with item 2.02 (results) made before the day `before`."""
    filings = sec.get_json(f"submissions/CIK{cik:010d}.json")["filings"]
    older = [f["name"] for f in filings.get("files", []) if f["filingTo"] >= FIRST_FILING]
    pages = [filings["recent"], *(sec.get_json(f"submissions/{name}") for name in older)]
    names = ["form", "items", "filingDate", "acceptanceDateTime", "accessionNumber"]
    table = pd.concat([pd.DataFrame({name: page[name] for name in names}) for page in pages])
    results = (table["form"] == "8-K") & table["items"].str.contains("2.02", regex=False)
    inside = (table["filingDate"] >= FIRST_FILING) & (table["filingDate"] < before)
    return table[results & inside].sort_values("acceptanceDateTime")


def _read_release(cik: int, accession: str) -> str:
    try:
        return release_text(sec.get_filing(cik, accession))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return ""
        raise


def fetch(ticker: str, cik: int, before: str) -> pd.DataFrame:
    """COLUMNS for every results filing of one company made before the day `before`."""
    filings = _results_filings(cik, before)
    return pd.DataFrame(
        {
            "ticker": ticker,
            "date": pd.to_datetime(filings["filingDate"]).dt.as_unit("ns").to_numpy(),
            "accepted": filings["acceptanceDateTime"].to_numpy(),
            "accession": filings["accessionNumber"].to_numpy(),
            "text": [_read_release(cik, number) for number in filings["accessionNumber"]],
        },
        columns=COLUMNS,
    )


def update_releases(
    tickers: list[str], before: str, folder: str | Path = FOLDER, ciks_path: str | Path = "ciks.csv"
) -> list[str]:
    """Save one file per ticker, skipping those already saved. Returns the tickers that failed.

    A file is written only once its ticker is complete, so a run that was stopped can be repeated.
    ValueError as soon as the SEC refuses, which it does without a contact in SEC_USER_AGENT.
    """
    folder = Path(folder) / f"before_{before}"
    folder.mkdir(parents=True, exist_ok=True)
    ciks = sec.read_ciks(ciks_path)
    failed = []
    for number, ticker in enumerate(tickers, start=1):
        path = folder / f"{ticker}.parquet"
        if path.exists():
            continue
        try:
            table = fetch(ticker, ciks[ticker], before)
        except Exception as exc:  # one bad ticker must not lose the others
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 403:
                raise ValueError("the SEC refused: set SEC_USER_AGENT to a contact") from exc
            log.warning("%s: not saved: %r", ticker, exc)
            failed.append(ticker)
            continue
        partial = path.with_suffix(".partial")
        table.to_parquet(partial, index=False, compression="zstd")
        partial.rename(path)
        print(f"{number}/{len(tickers)} {ticker}: {len(table)} releases", flush=True)
    return failed


def embed_releases(folder: str | Path) -> int:
    """Save FinBERT's numbers for each saved ticker that lacks them. Returns how many it did."""
    done = 0
    vectors = Path(folder) / "vectors"
    vectors.mkdir(exist_ok=True)
    for path in sorted(Path(folder).glob("*.parquet")):
        if (vectors / path.name).exists():
            continue
        table = pd.read_parquet(path).query("text != ''").reset_index(drop=True)
        numbers = [finbert.embed_text(text, PIECES) for text in table.pop("text")]
        numbers = np.array(numbers, dtype="float32").reshape(-1, finbert.VECTOR_SIZE)
        names = [f"v{i}" for i in range(finbert.VECTOR_SIZE)]
        table = table.join(pd.DataFrame(numbers, columns=names))
        partial = vectors / f"{path.stem}.partial"
        table.to_parquet(partial, index=False)
        partial.rename(vectors / path.name)
        done += 1
    return done


def read_vectors(folder: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """`ticker` and `date` of every release with text, and FinBERT's numbers, one row each."""
    tables = [
        pd.read_parquet(path) for path in sorted((Path(folder) / "vectors").glob("*.parquet"))
    ]
    if not tables:
        raise ValueError(f"{folder}: no vectors: run stockrec embed-releases")
    table = pd.concat(tables, ignore_index=True)
    return table[["ticker", "date"]], table.filter(regex=r"^v\d+$").to_numpy("float32")
