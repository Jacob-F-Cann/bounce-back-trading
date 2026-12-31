"""Round four of the model search: which groups of new inputs help the best boosted trees?"""

from pathlib import Path

from stockrec.extra_inputs import RANKED, RAW
from stockrec.model_search import Candidate, load_candidates

round_1 = load_candidates(Path("experiments/search_round_1.py"))
BEST = next(each for each in round_1 if each.name == "r1-boosted-03").model

GROUPS = [*RANKED, *RAW]
CANDIDATES = [Candidate(f"r4-{group}", BEST, f"all+{group}") for group in GROUPS]
CANDIDATES.append(Candidate("r4-everything", BEST, "all+everything"))
for left_out in GROUPS:
    others = "+".join(group for group in GROUPS if group != left_out)
    CANDIDATES.append(Candidate(f"r4-without-{left_out}", BEST, f"all+{others}"))
