"""Round nine of the model search: four more groups of inputs, added to the best single model.

Refitted every 63 days, as the best single model was. Each group alone, all four, then all but one.
"""

from pathlib import Path

from stockrec.model_search import Candidate, load_candidates

round_8 = load_candidates(Path("experiments/search_round_8.py"))
BEST = next(each for each in round_8 if each.name == "r8-boosted-27")
GROUPS = ["shape", "factors", "links", "seasons"]


def added(name: str, groups: list[str]) -> Candidate:
    return Candidate(f"r9-{name}", BEST.model, "+".join([BEST.inputs, *groups]))


CANDIDATES = [added(group, [group]) for group in GROUPS]
CANDIDATES.append(added("four", GROUPS))
CANDIDATES += [
    added(f"without-{left_out}", [group for group in GROUPS if group != left_out])
    for left_out in GROUPS
]
