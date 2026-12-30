"""Downloads from data.sec.gov."""

import gzip
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

GZIP_START = b"\x1f\x8b"


def get_json(path: str) -> dict:
    """One JSON document from data.sec.gov, at most 8 requests a second, 4 attempts."""
    agent = os.environ.get("SEC_USER_AGENT", "stock-recommender/0.1")
    headers = {"User-Agent": agent, "Accept-Encoding": "gzip"}
    for attempt in range(4):
        time.sleep(0.125 + 2 * attempt)
        try:
            request = urllib.request.Request(f"https://data.sec.gov/{path}", headers=headers)
            with urllib.request.urlopen(request, timeout=30) as reply:
                body = reply.read()
            return json.loads(gzip.decompress(body) if body.startswith(GZIP_START) else body)
        except Exception as exc:  # network, HTTP status, cut-off or bad JSON
            missing = isinstance(exc, urllib.error.HTTPError) and exc.code == 404
            if missing or attempt == 3:
                raise


def read_ciks(path: str | Path = "ciks.csv") -> dict[str, int]:
    """The SEC's number for each ticker."""
    return dict(pd.read_csv(path)[["ticker", "cik"]].itertuples(index=False))
