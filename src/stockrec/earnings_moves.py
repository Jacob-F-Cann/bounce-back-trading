"""How far a stock has moved around its results filings, for display. Size only, not direction."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from stockrec.views import Z80

WINDOW = 63  # trading days behind the usual range


class MoveSummary(NamedTuple):
    reports: int
    typical: float  # median size around reports
    typical_other: float  # median size at other times
    beat: float  # share of reports whose move went past the usual range
    beat_other: float  # the same share at other times


def two_day_moves(close: pd.Series, filings: pd.Series) -> pd.DataFrame:
    """Every move from the close before a day to the close after it.

    A filing may come before the open or after the close, so a report's move needs both days.
    One row per day with a full `WINDOW` before it: `size`; `usual`, the 80% range that the daily
    changes up to the close before the move implied; `beat`, whether `size` went past it;
    `report`, whether results were filed on that day; and `near`, whether the move shares a day
    with a report's move. A filing outside trading days counts on the next one.
    """
    price = close.dropna()
    values, n = price.to_numpy(), len(price)
    day = np.arange(WINDOW + 1, n - 1)  # positions with a full window before and a close after
    usual = Z80 * np.sqrt(2) * price.pct_change().rolling(WINDOW).std().to_numpy()
    filed = np.unique(price.index.searchsorted(filings))  # past the last close: never matched
    out = pd.DataFrame(
        {"size": np.abs(values[day + 1] / values[day - 1] - 1), "usual": usual[day - 1]},
        index=price.index[day],
    )
    out["beat"] = out["size"] > out["usual"]
    out["report"] = np.isin(day, filed)
    out["near"] = np.isin(day, np.concatenate([filed - 1, filed, filed + 1]))
    return out


def summary(moves: pd.DataFrame) -> MoveSummary:
    """Moves around reports beside the moves that share no day with one."""
    reports, others = moves[moves["report"]], moves[~moves["near"]]
    return MoveSummary(
        reports=len(reports),
        typical=float(reports["size"].median()),
        typical_other=float(others["size"].median()),
        beat=float(reports["beat"].mean()),
        beat_other=float(others["beat"].mean()),
    )
