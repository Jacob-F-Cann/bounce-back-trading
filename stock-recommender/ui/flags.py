"""The warning types and the "frothy" description, as the app words them."""

from typing import NamedTuple

import pandas as pd


class WarningType(NamedTuple):
    label: str
    explanation: str
    icon: str


# Keyed by the recommendation table's column. A new warning type is one new entry.
WARNINGS = {
    "risk_flag": WarningType(
        label="High volatility",
        explanation="One of the fifth of stocks expected to swing most over the next month.",
        icon=":material/show_chart:",
    ),
    "jump_flag": WarningType(
        label="5% day likely next week",
        explanation=(
            "One of the fifth of stocks most likely to move 5% or more, up or down, in a day "
            "next week. It covers the second to sixth trading day after the last price, "
            "not the very next one. It says nothing about direction."
        ),
        icon=":material/bolt:",
    ),
}

FROTH = 0.20  # distance above the 200-day average; a description, not a warning
FROTH_TAG = "20%+ above its 200-day average"
FROTH_NOTE = (
    "Frothy describes how far a price has run. In tests, no model here reliably "
    "predicted which frothy stocks would fall."
)


def active_warnings(row: pd.Series) -> list[str]:
    """The warning columns that are set for one row of the table."""
    return [
        column for column in WARNINGS if column in row and pd.notna(row[column]) and row[column]
    ]


def warning_labels(columns: list[str]) -> str:
    return ", ".join(WARNINGS[column].label for column in columns)
