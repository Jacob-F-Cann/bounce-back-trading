"""Standard classifier diagnostics from the out-of-sample scores a gate has already used.

They describe a finished test and must not be used to choose or tune a model.
"""

import numpy as np
import pandas as pd

SHARES = np.arange(1, 101) / 100  # share of each date's names that is flagged
BIN_EDGES = np.arange(0, 11) / 10  # calibration bins, ten points wide
MIN_BIN = 30  # a smaller bin says too little about a rate


def threshold_sweep(scored: pd.DataFrame, target: str, scorers: list[str]) -> pd.DataFrame:
    """Precision, recall and false alarm rate as more names are flagged on every date.

    Names are ranked within their date, as the warnings do, so scorers on different scales can
    be compared. Index (scorer, share); a share of 0.2 is the rule the app uses. Counts are
    pooled over dates. Empty if there are not two outcomes.
    """
    columns = ["precision", "recall", "false_alarms"]
    hit = scored[target].to_numpy() == 1
    if hit.all() or not hit.any():
        index = pd.MultiIndex.from_arrays([[], []], names=["scorer", "share"])
        return pd.DataFrame(index=index, columns=columns, dtype="float64")
    ranks = scored[scorers].groupby(level="date").rank(pct=True, method="first")
    parts = {}
    for name in scorers:
        # A name is flagged once the share exceeds this, as in evaluate.flag_top.
        needed = 1 - ranks[name].to_numpy() + 1e-9
        hits = np.searchsorted(np.sort(needed[hit]), SHARES)
        misses = np.searchsorted(np.sort(needed[~hit]), SHARES)
        parts[name] = pd.DataFrame(
            {
                "precision": hits / (hits + misses),
                "recall": hits / hit.sum(),
                "false_alarms": misses / (~hit).sum(),
            },
            index=pd.Index(SHARES, name="share"),
        )
    return pd.concat(parts, names=["scorer"])


def calibration(prob: pd.Series, outcome: pd.Series) -> pd.DataFrame:
    """Predicted against observed rate per ten-point bin; bins under MIN_BIN rows are dropped.

    Index `bin` 0..9 (bin 3 is 30% to 40%); columns predicted, observed, n.
    """
    data = pd.DataFrame({"predicted": prob, "observed": outcome}).dropna()
    bins = calibration_bin(data["predicted"]).rename("bin")
    out = data.groupby(bins).mean()
    out["n"] = bins.value_counts().reindex(out.index).astype("int64")
    return out[out["n"] >= MIN_BIN]


def said_and_happened(
    prob: pd.Series, outcome: pd.Series, groups: dict[str, pd.Series]
) -> pd.DataFrame:
    """Average prediction against the observed rate in each named group of rows.

    `groups` maps a name to a true-or-false Series on the same index. Groups under MIN_BIN
    rows are dropped. Columns n, predicted, observed.
    """
    rows = {
        name: {
            "n": inside.sum(),
            "predicted": prob[inside].mean(),
            "observed": outcome[inside].mean(),
        }
        for name, inside in groups.items()
        if inside.sum() >= MIN_BIN
    }
    out = pd.DataFrame.from_dict(rows, orient="index", columns=["n", "predicted", "observed"])
    return out.astype({"n": "int64"})


def calibration_bin(prob: pd.Series) -> pd.Series:
    """The bin number, 0 to 9, of each probability."""
    bins = np.digitize(prob, BIN_EDGES[1:-1])
    return pd.Series(bins, index=prob.index, dtype="int64")
