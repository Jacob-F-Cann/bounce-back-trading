import pytest

from stockrec import finbert

needs_model = pytest.mark.skipif(not finbert.is_installed(), reason="FinBERT is not downloaded")


def test_missing_packages_mean_not_installed(monkeypatch):
    monkeypatch.setattr(finbert, "find_spec", lambda name: None)
    assert not finbert.is_installed()


@needs_model
def test_tone_follows_the_meaning():
    titles = [
        "Profit rises sharply and the company raises its outlook",
        "Shares plunge as the company warns of heavy losses",
        "The company will hold its annual meeting in May",
    ]
    scores = finbert.score_titles(titles)
    assert scores[finbert.LABELS].sum(axis=1).tolist() == pytest.approx([1, 1, 1])
    assert scores[finbert.LABELS].idxmax(axis=1).tolist() == finbert.LABELS
    assert scores["tone"][0] > 0.5 > -0.5 > scores["tone"][1]


@needs_model
def test_scores_do_not_depend_on_the_other_titles():
    titles = [f"Quarter {n} profit falls" for n in range(finbert.BATCH + 1)]
    together = finbert.score_titles(titles)["tone"]
    alone = finbert.score_titles(titles[-1:])["tone"][0]
    assert together.iloc[-1] == pytest.approx(alone, abs=1e-4)


@needs_model
def test_no_titles():
    assert finbert.score_titles([]).empty


@needs_model
def test_embedding_reads_only_the_first_pieces_and_leaves_tone_alone():
    before = finbert.score_titles(["Profit rises sharply"])["tone"][0]
    start = "profit " * finbert.PIECE
    one = finbert.embed_text(start, 1)
    assert one.shape == (finbert.VECTOR_SIZE,)
    assert finbert.embed_text(start + "losses " * 50, 1) == pytest.approx(one)
    assert finbert.embed_text(start + "losses " * 50, 2) != pytest.approx(one, abs=1e-3)
    assert finbert.score_titles(["Profit rises sharply"])["tone"][0] == pytest.approx(before)
    with pytest.raises(ValueError, match="no words"):
        finbert.embed_text("", 1)
