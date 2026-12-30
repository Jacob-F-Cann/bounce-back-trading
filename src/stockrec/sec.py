"""Downloads from the SEC."""

import gzip
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

GZIP_START = b"\x1f\x8b"


def _download(url: str) -> bytes:
    """One document, at most 8 requests a second, 4 attempts; none after a 403 or 404."""
    agent = os.environ.get("SEC_USER_AGENT", "stock-recommender/0.1")
    headers = {"User-Agent": agent, "Accept-Encoding": "gzip"}
    for attempt in range(4):
        time.sleep(0.125 + 2 * attempt)
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as reply:
                body = reply.read()
            return gzip.decompress(body) if body.startswith(GZIP_START) else body
        except Exception as exc:  # network, HTTP status or cut-off
            final = isinstance(exc, urllib.error.HTTPError) and exc.code in (403, 404)
            if final or attempt == 3:
                raise


def get_json(path: str) -> dict:
    """One JSON document from data.sec.gov."""
    return json.loads(_download(f"https://data.sec.gov/{path}"))


def get_filing(cik: int, accession: str) -> str:
    """One complete filing, with its exhibits, as text."""
    folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}"
    return _download(f"{folder}/{accession}.txt").decode("utf-8", errors="replace")


def read_ciks(path: str | Path = "ciks.csv") -> dict[str, int]:
    """The SEC's number for each ticker."""
    return dict(pd.read_csv(path)[["ticker", "cik"]].itertuples(index=False))
