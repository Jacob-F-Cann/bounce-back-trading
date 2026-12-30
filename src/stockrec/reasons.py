"""The `reasons` text of the recommendations table: why a name ranks where it does."""

import math

import pandas as pd

from stockrec.config import FEATURE_NAMES, FEATURES, Config

MIN_CORR = 0.3  # weaker matches are not worth calling "moves like"
# screen input -> (wording of the strength, +1 if a high value is good, -1 if a low one is)
STRENGTHS = {
    "mom_12_1": (FEATURE_NAMES["mom_12_1"], 1),
    "vol_63": ("low volatility", -1),
    "dist_sma_200": (FEATURE_NAMES["dist_sma_200"], 1),
    "drawdown_252": ("closeness to high", 1),
}
JUMP_CAUTION = "caution: likely to move 5% or more in a day next week"


def _screen_failures(values: pd.Series, flags: pd.Series, cfg: Config) -> list[str]:
    """Why a name was screened out, from its feature values and screen flags."""
    if not flags["pass_history"]:
        return ["not enough price history"]
    traded, floor = values["dollar_vol_21"] / 1e6, cfg.min_dollar_vol / 1e6
    volatility, fall = values["vol_63"], values["drawdown_252"]
    messages = {
        "pass_liquidity": f"failed liquidity: ${traded:.1f}M < ${floor:.1f}M daily volume",
        "pass_volatility": f"failed volatility: {volatility:.0%} > {cfg.max_vol:.0%}",
        "pass_drawdown": f"failed drawdown: {fall:.0%} < {cfg.max_drawdown:.0%}",
    }
    return [text for flag, text in messages.items() if not flags[flag]]


def _strength_shares(features_now: pd.DataFrame, has_history: pd.Series) -> pd.DataFrame:
    """For each screen input, the share of names at or above each one; smaller is stronger."""
    values = features_now.loc[has_history, list(STRENGTHS)]
    shares = {}
    for column, (_, sign) in STRENGTHS.items():
        shares[column] = (-sign * values[column]).rank(method="max", pct=True)
    return pd.DataFrame(shares)


def _screen_strengths(shares: pd.Series) -> list[str]:
    """Up to three screen inputs on which the name is in the better half."""
    best = shares[shares <= 0.5].nsmallest(3)
    return [f"{STRENGTHS[column][0]} in top {math.ceil(v * 10)}0%" for column, v in best.items()]


def _model_drivers(contributions: pd.Series, above_median: pd.Series) -> list[str]:
    """Up to three features that raise the model's probability for the name."""
    drivers = contributions[contributions > 0].nlargest(3).index
    return [f"model: {'high' if above_median[f] else 'low'} {FEATURE_NAMES[f]}" for f in drivers]


def _is_set(flag) -> bool:
    """True only for a real True: a missing column or an unscored name is not a warning."""
    return pd.notna(flag) and bool(flag)


def _watchlist_link(row: pd.Series) -> list[str]:
    if row["in_watchlist"]:
        return ["on your watchlist"]
    if row["interest"] >= MIN_CORR:
        return [f"moves like {row['similar_to']} (corr {row['interest']:.2f})"]
    return []


def _cautions(row: pd.Series) -> list[str]:
    """Display-only warnings. A flag without a probability comes from the simple rule."""
    cautions = []
    if row["sentiment_label"] == "negative":
        cautions.append("caution: negative recent headlines")
    if _is_set(row["risk_flag"]):
        if pd.notna(row["risk_prob"]):
            cautions.append(
                "caution: likely to be among the most volatile fifth over the next month"
            )
        else:
            cautions.append("caution: high recent volatility (simple rule)")
    if _is_set(row.get("jump_flag")):
        rule = "" if pd.notna(row["jump_prob"]) else " (simple rule)"
        cautions.append(JUMP_CAUTION + rule)
    return cautions


def write_reasons(
    table: pd.DataFrame,
    features_now: pd.DataFrame,
    screen_now: pd.DataFrame,
    cfg: Config,
    contributions: pd.DataFrame | None = None,
) -> pd.Series:
    """One "; "-joined text per row of the recommendations `table`.

    Screened-out names say what they failed. Others say what ranks them: screen strengths, or
    the model's drivers when `signal_source` is "model". Links and cautions follow.
    """
    has_history = screen_now["pass_history"].reindex(table.index).astype(bool)
    shares = _strength_shares(features_now, has_history)
    above_median = features_now[FEATURES].dropna().rank(pct=True) > 0.5
    reasons = []
    for ticker, row in table.iterrows():
        items = []
        if not row["passed"]:
            items = _screen_failures(features_now.loc[ticker], screen_now.loc[ticker], cfg)
        elif row["signal_source"] == "screen":
            items = _screen_strengths(shares.loc[ticker])
        elif contributions is not None:
            items = _model_drivers(contributions.loc[ticker], above_median.loc[ticker])
        items += _watchlist_link(row) + _cautions(row)
        reasons.append("; ".join(items))
    return pd.Series(reasons, index=table.index, dtype="str")
