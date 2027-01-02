"""Summaries of the model searches' results for the app: tries by approach, what inputs added."""

from typing import NamedTuple

import pandas as pd

from stockrec.extra_inputs import RANKED, RAW
from stockrec.teaching import BLEND, BOOSTED, FOREST, LINEAR, NETWORK

# By a part of the try's name. The "order" tries are networks that learn to rank.
NAMED_KINDS = {"forest": FOREST, "linear": LINEAR, "network": NETWORK, "order": NETWORK}
APP_RETRAIN = 63  # trading days between fits of the app's models
GROUPS_BASE = "r1-boosted-03"  # round four added each group of inputs to this model


class AppModel(NamedTuple):
    """The app's current model in the results of one search."""

    name: str
    approach: str  # also the approach of every other try with "app" in its name


# By the names of model_search.QUESTIONS.
APP_MODELS = {"jump": AppModel("app-current", BOOSTED), "volatility": AppModel("app-0", LINEAR)}
# Tries that gave the app's volatility model more inputs.
VOLATILITY_INPUTS = {
    "timing": "v4-app-timing",
    "nine": "app-3",
    "expected": "v4-app-expected",
    "ten": "v4-app-all",
}


def _approach(row: pd.Series, app: AppModel) -> str:
    """Every try that names no kind, and is not the app's kind of model, is boosted trees."""
    if row["target"] == "blend":
        return BLEND
    parts = row["name"].split("-")
    if "app" in parts:
        return app.approach
    return next((kind for part, kind in NAMED_KINDS.items() if part in parts), BOOSTED)


def tries(results: pd.DataFrame, question: str) -> pd.DataFrame:
    """`auc` of every try, by approach and name."""
    approach = results.apply(_approach, axis=1, app=APP_MODELS[question])
    return results.assign(approach=approach).set_index(["approach", "name"])[["auc"]]


def app_score(results: pd.DataFrame, question: str) -> float:
    """The app's current model, refitted as often as the app does."""
    return results.set_index(["name", "retrain"]).loc[
        (APP_MODELS[question].name, APP_RETRAIN), "auc"
    ]


def group_gains(results: pd.DataFrame) -> pd.Series:
    """What each group of new inputs added alone in the search for 5% days, largest first."""
    yearly = results[results["retrain"] == 252].set_index("name")["auc"]
    gains = {group: yearly[f"r4-{group}"] - yearly[GROUPS_BASE] for group in RANKED | RAW}
    return pd.Series(gains).sort_values(ascending=False)


def volatility_gains(results: pd.DataFrame) -> pd.Series:
    """What more inputs added to the app's own volatility model, largest first."""
    scores = results[results["retrain"] == APP_RETRAIN].set_index("name")["auc"]
    gains = {inputs: scores[name] for inputs, name in VOLATILITY_INPUTS.items()}
    return (pd.Series(gains) - app_score(results, "volatility")).sort_values(ascending=False)
