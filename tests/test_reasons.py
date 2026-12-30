import pandas as pd

from stockrec.config import FEATURES, Config
from stockrec.reasons import JUMP_CAUTION, write_reasons

NAMES = ["A", "B", "OUT"]
FEATURES_NOW = pd.DataFrame({f: [1.0, 2.0, 3.0] for f in FEATURES}, index=NAMES)
FEATURES_NOW["dollar_vol_21"] = 5e6
SCREEN_NOW = pd.DataFrame(
    {
        "pass_history": True,
        "pass_liquidity": [True, True, False],
        "pass_volatility": True,
        "pass_drawdown": True,
    },
    index=NAMES,
)
TABLE = pd.DataFrame(
    {
        "passed": [True, True, False],
        "signal_source": "model",
        "in_watchlist": [True, False, False],
        "interest": [1.0, 0.5, 0.0],
        "similar_to": ["", "A", ""],
        "sentiment_label": ["neutral", "negative", "neutral"],
        "risk_prob": [float("nan"), 0.9, float("nan")],
        "risk_flag": pd.array([True, True, pd.NA], dtype="boolean"),
    },
    index=NAMES,
)


def test_reasons_by_case():
    contributions = pd.DataFrame(0.0, index=NAMES, columns=FEATURES)
    contributions.loc[:, "rsi_14"] = 1.0
    out = write_reasons(TABLE, FEATURES_NOW, SCREEN_NOW, Config(), contributions)
    assert out["A"].split("; ") == [
        "model: low RSI",
        "on your watchlist",
        "caution: high recent volatility (simple rule)",
    ]
    assert "moves like A (corr 0.50)" in out["B"] and "most volatile fifth" in out["B"]
    assert out["OUT"] == "failed liquidity: $5.0M < $10.0M daily volume"
    assert JUMP_CAUTION not in "".join(out)  # no jump columns
