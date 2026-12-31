"""Models that pick a strategy's better trades: simple ones first. See docs/STRATEGY_PLAN.md."""

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stockrec.trade_models import Picker

GROUPS = ("own", "price", "all")


def filled(*steps):
    """A pipeline that first fills unknown inputs with the middle value it learned from."""
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), *steps)


def linear(name, model, target):
    return [
        Picker(f"{name}-{inputs}", filled(StandardScaler(), model), inputs, target)
        for inputs in GROUPS
    ]


def boosted(leaves, trees):
    settings = {
        "learning_rate": 0.03,
        "max_iter": trees,
        "max_leaf_nodes": leaves,
        "min_samples_leaf": 50,
        "l2_regularization": 10.0,
        "max_features": 0.5,
        "early_stopping": False,
        "random_state": 0,
    }
    kinds = {"beat": HistGradientBoostingClassifier, "result": HistGradientBoostingRegressor}
    return [
        Picker(f"boosted-{leaves}x{trees}-{target}-{inputs}", kind(**settings), inputs, target)
        for target, kind in kinds.items()
        for inputs in ("own", "all")
    ]


def forest(smallest):
    settings = {
        "n_estimators": 300,
        "min_samples_leaf": smallest,
        "max_features": "sqrt",
        "random_state": 0,
    }
    kinds = {"beat": RandomForestClassifier, "result": RandomForestRegressor}
    return [
        Picker(f"forest-{smallest}-{target}-{inputs}", filled(kind(**settings)), inputs, target)
        for target, kind in kinds.items()
        for inputs in ("own", "all")
    ]


PICKERS = [
    *linear("logistic-weak", LogisticRegression(C=0.1, max_iter=2000), "beat"),
    *linear("logistic-strong", LogisticRegression(C=0.001, max_iter=2000), "beat"),
    *linear("ridge-weak", Ridge(100.0), "result"),
    *linear("ridge-strong", Ridge(10_000.0), "result"),
    *boosted(4, 100),
    *boosted(8, 200),
    *forest(20),
    *forest(100),
]
