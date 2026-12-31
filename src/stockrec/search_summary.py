"""Summaries of docs/search_results.csv for the app: tries by approach, and what inputs added."""

import pandas as pd

from stockrec.extra_inputs import RANKED, RAW
from stockrec.teaching import BLEND, BOOSTED, FOREST, LINEAR, NETWORK

NAMED_KINDS = {"-forest-": FOREST, "-linear-": LINEAR, "-network-": NETWORK}
GROUPS_BASE = "r1-boosted-03"  # round four added each group of inputs to this model


def _approach(row: pd.Series) -> str:
    """Every try that names no other kind is boosted trees, the app's own model included."""
    if row["target"] == "blend":
        return BLEND
    return next((kind for part, kind in NAMED_KINDS.items() if part in row["name"]), BOOSTED)


def tries(results: pd.DataFrame) -> pd.DataFrame:
    """`auc` of every try, by approach and name."""
    approach = results.apply(_approach, axis=1)
    return results.assign(approach=approach).set_index(["approach", "name"])[["auc"]]


def app_score(results: pd.DataFrame) -> float:
    """The app's current model, refitted as often as the app does."""
    return results.set_index(["name", "retrain"]).loc[("app-current", 63), "auc"]


def group_gains(results: pd.DataFrame) -> pd.Series:
    """What each group of new inputs added alone, largest first."""
    yearly = results[results["retrain"] == 252].set_index("name")["auc"]
    gains = {group: yearly[f"r4-{group}"] - yearly[GROUPS_BASE] for group in RANKED | RAW}
    return pd.Series(gains).sort_values(ascending=False)
