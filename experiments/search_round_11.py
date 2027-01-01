"""Round eleven of the model search: do the earnings inputs of the volatility search help here?

Each member of r10-blend keeps its settings and gets the `expected` and `week` groups. So do the
single trees with two more random seeds, and the app's settings on the app's own inputs.
"""

from pathlib import Path

from stockrec.model_search import Candidate, load_candidates

NEW = "expected+week"
WITH_SEASONS = [
    each
    for each in load_candidates(Path("experiments/search_round_10.py"))
    if not each.name.startswith("r10-old")
]
(APP,) = (
    each
    for each in load_candidates(Path("experiments/search_round_1.py"))
    if each.name == "app-current"
)


def renewed(old: Candidate, name: str) -> Candidate:
    return Candidate(name, old.model, f"{old.inputs}+{NEW}", old.target)


CANDIDATES = [renewed(APP, "r11-app")]
CANDIDATES += [renewed(each, each.name.replace("r10-", "r11-")) for each in WITH_SEASONS]
