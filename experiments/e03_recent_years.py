"""Experiment 3: give recent years more weight in training."""

from functools import partial

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from stockrec.night import Version

NUMBER = 3


def recent_first(X_train, y_train, X_test, half_life):
    """The current trees, with each row's weight halved for every `half_life` years of age."""
    days = X_train.index.get_level_values("date")
    age = (days.max() - days).days / 365.25
    # The current model's settings, from jump.py.
    model = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=200, random_state=0
    )
    model.fit(X_train, y_train, sample_weight=np.asarray(0.5 ** (age / half_life)))
    return model.predict_proba(X_test)[:, 1]


VERSIONS = {f"half_life_{n}": Version(partial(recent_first, half_life=n)) for n in (2, 4, 8)}
