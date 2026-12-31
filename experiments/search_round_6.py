"""Round six of the model search: do inputs after published quant strategies help?

Each group is added to round five's best trees, then all of them, then all but one.
"""

from pathlib import Path

from stockrec.model_search import Candidate, load_candidates
from stockrec.quant_inputs import RANKED, RAW

round_5 = load_candidates(Path("experiments/search_round_5.py"))
BEST = next(each for each in round_5 if each.name == "r5-boosted-27")

GROUPS = [*RANKED, *RAW]


def added(name: str, groups: list[str]) -> Candidate:
    return Candidate(f"r6-{name}", BEST.model, "+".join([BEST.inputs, *groups]))


CANDIDATES = [added(group, [group]) for group in GROUPS]
CANDIDATES.append(added("quant", GROUPS))
CANDIDATES += [
    added(f"without-{left_out}", [group for group in GROUPS if group != left_out])
    for left_out in GROUPS
]
