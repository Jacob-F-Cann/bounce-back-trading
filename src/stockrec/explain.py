"""SHAP values: how much each input pushed a model's score up or down, in log-odds."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

SAMPLE = 2000  # past rows explained: enough for a clear picture, quick to calculate


class Explained(NamedTuple):
    """SHAP values and the ranked inputs behind them, both rows x inputs."""

    values: pd.DataFrame
    inputs: pd.DataFrame


class Explanation(NamedTuple):
    baseline: float  # score before any input is known; plus a row's values, gives its score
    today: Explained  # one row per stock
    past: Explained  # a random sample of the training rows
    interactions: pd.DataFrame  # input x input: average size of each joint effect


def linear_values(model, X: pd.DataFrame) -> pd.DataFrame:
    """SHAP values of a scaler and logistic regression, measured from the training average."""
    if not isinstance(model[-1], LogisticRegression):
        raise ValueError("linear_values supports the logit model only")
    values = model[0].transform(X) * model[-1].coef_[0]
    return pd.DataFrame(values, index=X.index, columns=X.columns)


def _sample(training_rows: pd.DataFrame) -> pd.DataFrame:
    return training_rows.sample(min(SAMPLE, len(training_rows)), random_state=0)


def explain_linear(model, today: pd.DataFrame, training_rows: pd.DataFrame) -> Explanation:
    """Each input acts on its own in a linear model, so every interaction is zero."""
    past = _sample(training_rows)
    names = today.columns
    return Explanation(
        baseline=float(model[-1].intercept_[0]),
        today=Explained(linear_values(model, today), today),
        past=Explained(linear_values(model, past), past),
        interactions=pd.DataFrame(0.0, index=names, columns=names),
    )


def explain_trees(model, today: pd.DataFrame, training_rows: pd.DataFrame) -> Explanation:
    """SHAP values and interactions of a gradient-boosted tree classifier."""
    import shap  # here because it takes seconds to import and most commands never need it

    explainer = shap.TreeExplainer(model)

    def explain(X: pd.DataFrame) -> Explained:
        values = explainer.shap_values(X) if len(X) else np.empty(X.shape)
        return Explained(pd.DataFrame(values, index=X.index, columns=X.columns), X)

    past = _sample(training_rows)
    # A joint effect is split equally between its two inputs, so the two halves are added.
    joint = 2 * np.abs(explainer.shap_interaction_values(past)).mean(axis=0)
    np.fill_diagonal(joint, 0.0)
    names = today.columns
    return Explanation(
        baseline=float(np.ravel(explainer.expected_value)[0]),
        today=explain(today),
        past=explain(past),
        interactions=pd.DataFrame(joint, index=names, columns=names),
    )


def related_inputs(explanation: Explanation, min_share: float = 0.1, most: int = 4) -> list:
    """Pairs of inputs that work together, strongest first, as (input, partner) names.

    A pair counts if its joint effect is at least `min_share` of the average effect of its
    stronger input, which is named first.
    """
    size = explanation.past.values.abs().mean()
    pairs = []
    names = list(size.sort_values(ascending=False).index)
    for i, first in enumerate(names):
        for partner in names[i + 1 :]:
            joint = explanation.interactions.loc[first, partner]
            if joint > 0 and joint >= min_share * size[first]:
                pairs.append((joint, first, partner))
    return [(first, partner) for _, first, partner in sorted(pairs, reverse=True)[:most]]
