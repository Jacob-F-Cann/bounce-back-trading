import urllib.error

import numpy as np
import pandas as pd
import pytest

from stockrec import finbert, releases, sec

FILING = """<DOCUMENT>
<TYPE>8-K
<TEXT>cover page</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-99.1
<TEXT><html><style>p {}</style><p>Sales rose&nbsp;5%</p>
<p>AT&amp;T</p></TEXT>
</DOCUMENT>"""


def page(rows):
    names = ["form", "items", "filingDate", "acceptanceDateTime", "accessionNumber"]
    return {name: list(column) for name, column in zip(names, zip(*rows, strict=True), strict=True)}


RECENT = page(
    [
        ("8-K", "2.02,9.01", "2018-01-02", "2018-01-02T21:00:00.000Z", "too-late"),
        ("8-K", "2.02,9.01", "2017-10-20", "2017-10-20T20:05:00.000Z", "b-2"),
        ("8-K", "5.02", "2017-09-01", "2017-09-01T20:05:00.000Z", "other-item"),
        ("10-Q", "2.02", "2017-08-01", "2017-08-01T20:05:00.000Z", "other-form"),
    ]
)
OLDER = page([("8-K", "2.02", "2005-01-20", "2005-01-20T13:00:00.000Z", "a-1")])


@pytest.fixture
def web(monkeypatch, tmp_path):
    asked = []
    documents = {
        "submissions/CIK0000000007.json": {
            "filings": {"recent": RECENT, "files": [{"name": "old.json", "filingTo": "2006-01-01"}]}
        },
        "submissions/old.json": OLDER,
    }

    def get_filing(cik, accession):
        asked.append(accession)
        return FILING

    monkeypatch.setattr(sec, "get_json", lambda path: documents[path])
    monkeypatch.setattr(sec, "get_filing", get_filing)
    (tmp_path / "ciks.csv").write_text("ticker,cik\nAAA,7\nBAD,8\n")
    return asked, tmp_path


def refuse(code):
    def get_filing(cik, accession):
        raise urllib.error.HTTPError("url", code, "", None, None)

    return get_filing


def test_release_text_is_the_first_exhibit_without_markup():
    assert releases.release_text(FILING) == "Sales rose 5% AT&T"
    assert releases.release_text("<DOCUMENT>\n<TYPE>8-K\n<TEXT>x</TEXT>") == ""


def test_only_results_filings_before_the_day_are_fetched(web):
    table = releases.fetch("AAA", 7, "2018-01-01")
    assert list(table.columns) == releases.COLUMNS
    assert table["accession"].tolist() == ["a-1", "b-2"] == web[0]
    assert table["date"].max() < pd.Timestamp("2018-01-01")


def test_a_saved_ticker_is_skipped_and_a_failed_one_is_named(web):
    asked, folder = web
    for _ in range(2):
        failed = releases.update_releases(
            ["AAA", "BAD"], "2018-01-01", folder / "out", folder / "ciks.csv"
        )
        assert failed == ["BAD"]
    assert asked == ["a-1", "b-2"]
    saved = list((folder / "out" / "before_2018-01-01").iterdir())
    assert [path.name for path in saved] == ["AAA.parquet"]


def test_a_missing_filing_is_empty_but_a_refusal_stops_the_run(web, monkeypatch):
    monkeypatch.setattr(sec, "get_filing", refuse(404))
    assert releases.fetch("AAA", 7, "2018-01-01")["text"].tolist() == ["", ""]
    monkeypatch.setattr(sec, "get_filing", refuse(403))
    folder = web[1]
    with pytest.raises(ValueError, match="set SEC_USER_AGENT"):
        releases.update_releases(["AAA"], "2018-01-01", folder / "out", folder / "ciks.csv")


def test_each_release_with_text_gets_its_numbers_once(web, monkeypatch):
    folder = web[1]
    dates = pd.to_datetime(["2005-01-20", "2005-04-20", "2005-07-20"])
    saved = pd.DataFrame({"ticker": "AAA", "date": dates, "text": ["one", "", "three"]})
    saved.to_parquet(folder / "AAA.parquet")
    read = []

    def embed_text(text, pieces):
        read.append(text)
        return np.full(finbert.VECTOR_SIZE, len(text))

    monkeypatch.setattr(finbert, "embed_text", embed_text)
    with pytest.raises(ValueError, match="run stockrec embed-releases"):
        releases.read_vectors(folder)
    assert [releases.embed_releases(folder) for _ in range(2)] == [1, 0]
    table, numbers = releases.read_vectors(folder)
    assert read == ["one", "three"] and table["date"].tolist() == [dates[0], dates[2]]
    assert numbers.shape == (2, finbert.VECTOR_SIZE) and numbers[:, 0].tolist() == [3, 5]
