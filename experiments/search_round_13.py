"""Round thirteen of the model search: every member of r11-blend learns from every trading day.

Refitted every 63 days. The settings are adjusted for the extra rows as in round twelve. The
single trees also get two more random seeds.
"""

from dataclasses import replace
from pathlib import Path

from sklearn.base import clone

from stockrec.model_search import Candidate, load_candidates

ROWS = 5  # times as many rows as with one training date in five


def every_day(old: Candidate) -> Candidate:
    settings = old.model.get_params()
    if "passes" in settings:
        changed = {"passes": -(-settings["passes"] // ROWS)}
    else:
        changed = {"min_samples_leaf": ROWS * settings["min_samples_leaf"]}
    model = clone(old.model).set_params(**changed)
    return replace(old, name=old.name.replace("r11-", "r13-"), model=model, train_every=1)


CANDIDATES = [
    every_day(each)
    for each in load_candidates(Path("experiments/search_round_11.py"))
    if each.name != "r11-app"
]
