"""Experiment 13: a random forest on the current volatility model's inputs."""

from sklearn.ensemble import RandomForestClassifier

from stockrec.night import Version

NUMBER = 13


def forest(leaf: int) -> Version:
    def fit_predict(X_train, y_train, X_test):
        model = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=leaf, max_samples=0.5, n_jobs=6, random_state=0
        )
        return model.fit(X_train, y_train).predict_proba(X_test)[:, 1]

    return Version(fit_predict)


VERSIONS = {"leaf_50": forest(50), "leaf_200": forest(200), "leaf_1000": forest(1000)}
