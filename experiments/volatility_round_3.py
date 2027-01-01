"""Round three of the volatility search: is round two's gain luck?

The best model again with other random seeds. The round's averages of earlier models are listed
in docs/VOLATILITY_SEARCH.md.
"""

from pathlib import Path

from sklearn.base import clone

from stockrec.model_search import Candidate, load_candidates

tried = {each.name: each for each in load_candidates(Path("experiments/volatility_round_2.py"))}
best = tried["v2-boosted-02"]
CANDIDATES = [
    Candidate(
        f"v3-seed-{seed}", clone(best.model).set_params(random_state=seed), best.inputs, best.target
    )
    for seed in (1, 2)
]
