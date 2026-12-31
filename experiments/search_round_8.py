"""Round eight of the model search: do the new inputs help every member of the best blend?

Each member of r5-blend keeps its settings and gets the groups that helped in round six.
"""

from pathlib import Path

from stockrec.model_search import Candidate, load_candidates

NEW = "own+trend+vix"
MEMBERS = [
    "r4-without-sizes",
    "r5-boosted-27",
    "r5-boosted-22",
    "r5-forest-00",
    "r5-network-05",
    "r5-network-17",
    "r5-network-08",
]

tried = {
    each.name: each
    for number in (4, 5)
    for each in load_candidates(Path(f"experiments/search_round_{number}.py"))
}


def renewed(name: str) -> Candidate:
    old = tried[name]
    return Candidate(f"r8-{name[3:]}", old.model, f"{old.inputs}+{NEW}", old.target)


CANDIDATES = [renewed(name) for name in MEMBERS]
