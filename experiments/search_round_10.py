"""Round ten of the model search: does the same week of past years help the best blend?

Each member of r8-blend keeps its settings and gets the seasons group. The single trees are also
refitted with two more random seeds, with and without that group.
"""

from pathlib import Path

from sklearn.base import clone

from stockrec.model_search import Candidate, load_candidates

MEMBERS = load_candidates(Path("experiments/search_round_8.py"))
TREES = next(each for each in MEMBERS if each.name == "r8-boosted-27")


def with_seasons(old: Candidate) -> Candidate:
    name = old.name.replace("r8-", "r10-")
    return Candidate(name, old.model, f"{old.inputs}+seasons", old.target)


def reseeded(name: str, inputs: str, seed: int) -> Candidate:
    model = clone(TREES.model).set_params(random_state=seed)
    return Candidate(f"r10-{name}-seed-{seed}", model, inputs)


CANDIDATES = [with_seasons(each) for each in MEMBERS]
for number in (1, 2):
    CANDIDATES.append(reseeded("old", TREES.inputs, number))
    CANDIDATES.append(reseeded("seasons", f"{TREES.inputs}+seasons", number))
