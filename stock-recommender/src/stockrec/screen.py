"""Hard screens and a simple soft score. Uses only the features at each date."""

import pandas as pd

from stockrec.config import FEATURES, Config


def apply_screen(features: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Pass/fail flags and a 0 to 1 `screen_score`, on the same index as `features`."""
    out = pd.DataFrame(index=features.index)
    out["pass_history"] = features[[*FEATURES, "dollar_vol_21"]].notna().all(axis=1)
    # Comparisons with NaN are False.
    out["pass_liquidity"] = features["dollar_vol_21"] >= cfg.min_dollar_vol
    out["pass_volatility"] = features["vol_63"] <= cfg.max_vol
    out["pass_drawdown"] = features["drawdown_252"] >= cfg.max_drawdown
    out["passed"] = out.all(axis=1)

    rows = features[out["pass_history"]]
    parts = rows[["mom_12_1", "vol_63", "dist_sma_200", "drawdown_252"]].copy()
    parts["vol_63"] = -parts["vol_63"]  # low volatility ranks high
    score = parts.groupby(level="date").rank(pct=True).mean(axis=1)
    out["screen_score"] = score.reindex(features.index)
    return out
