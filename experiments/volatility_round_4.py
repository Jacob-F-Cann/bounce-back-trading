"""Round four of the volatility search: volatility with the reactions to reports kept apart.

Every member of v3-blend keeps its settings and gets the `expected` inputs. Three logistic
regressions, the app's kind of model, show what those inputs do without trees.
"""

from pathlib import Path

from sklearn.base import clone

from stockrec.model import build_model
from stockrec.model_search import Candidate, load_candidates

NEW = "expected"
MEMBERS = [
    "v1-boosted-08",
    "v2-boosted-02",
    "v2-boosted-04",
    "v2-forest-00",
    "v1-network-02",
    "v1-network-05",
    "v2-network-04",
]
tried = {
    each.name: each
    for number in (1, 2)
    for each in load_candidates(Path(f"experiments/volatility_round_{number}.py"))
}


def renewed(name: str) -> Candidate:
    old = tried[name]
    return Candidate(f"v4-from-{name}", old.model, f"{old.inputs}+{NEW}", old.target)


best = renewed("v2-boosted-02")
CANDIDATES = [
    Candidate(f"v4-app-{name}", build_model("logit"), inputs, "high_vol")
    for name, inputs in {
        "timing": "risk+timing",
        "expected": f"risk+{NEW}",
        "all": best.inputs,
    }.items()
]
CANDIDATES += [renewed(name) for name in MEMBERS]
CANDIDATES += [
    Candidate(
        f"v4-seed-{seed}", clone(best.model).set_params(random_state=seed), best.inputs, best.target
    )
    for seed in (1, 2)
]
