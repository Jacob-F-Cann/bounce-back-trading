"""Experiment 6: boosted trees on the volatility model's own four inputs."""

from sklearn.ensemble import HistGradientBoostingClassifier

from stockrec.night import Version

NUMBER = 6


def trees(**settings) -> Version:
    def fit_predict(X_train, y_train, X_test):
        # No early stopping, so the order of the rows cannot change the scores.
        model = HistGradientBoostingClassifier(
            **settings, min_samples_leaf=200, early_stopping=False, random_state=0
        )
        return model.fit(X_train, y_train).predict_proba(X_test)[:, 1]

    return Version(fit_predict)


VERSIONS = {
    "standard": trees(max_depth=3, learning_rate=0.05, max_iter=150),
    "shallow": trees(max_depth=2, learning_rate=0.05, max_iter=150),
    "slow": trees(max_depth=3, learning_rate=0.02, max_iter=150),
}
