"""FinBERT: the tone of a headline, read by a language model trained on financial text.

It judges wording, not prices, so it is display-only like the word-list score in news.py.
The packages and the model are optional and large. Nothing here ever downloads them.
"""

from functools import cache
from importlib.util import find_spec

import pandas as pd

MODEL = "ProsusAI/finbert"  # licence: CC BY-NC-SA 4.0, non-commercial
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"  # fixed, so that scores can be repeated
LABELS = ["positive", "negative", "neutral"]
BATCH = 32
MAX_TOKENS = 128  # far longer than a headline


def is_installed() -> bool:
    """Whether the packages and the downloaded model are on this computer."""
    if find_spec("torch") is None or find_spec("transformers") is None:
        return False
    from huggingface_hub import try_to_load_from_cache

    return isinstance(try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION), str)


@cache
def _load():
    """The tokenizer and model, read from disk once."""
    # Imported here because they take seconds and most runs never need them.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = {"revision": REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, **source)
    return tokenizer, AutoModelForSequenceClassification.from_pretrained(MODEL, **source).eval()


def score_titles(titles: list[str]) -> pd.DataFrame:
    """One row per title: the chance of each of LABELS, and `tone` = positive - negative."""
    import torch

    tokenizer, model = _load()
    names = [model.config.id2label[i].lower() for i in range(len(LABELS))]
    parts = []
    for start in range(0, len(titles), BATCH):
        batch = titles[start : start + BATCH]
        tokens = tokenizer(
            batch, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt"
        )
        with torch.inference_mode():
            chances = model(**tokens).logits.softmax(dim=1)
        parts.append(pd.DataFrame(chances.double().numpy(), columns=names))
    out = (
        pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=LABELS, dtype=float)
    )
    return out[LABELS].assign(tone=out["positive"] - out["negative"])
