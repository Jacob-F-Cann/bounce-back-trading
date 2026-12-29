"""Equations page: docs/EQUATIONS.md, one tab per section, with the current settings."""

import re

import pandas as pd
import streamlit as st

from app_pages import loading
from app_pages.view import View
from stockrec.config import Config

EQUATIONS_FILE = loading.ROOT / "docs/EQUATIONS.md"
SETTINGS_TAB = "Symbols"


def _settings(cfg: Config) -> pd.DataFrame:
    """Each symbol whose value is a setting, read from the configuration the app runs with."""
    rows = [
        ("$h$", "Days ahead, both monthly models", f"{cfg.horizon}"),
        ("$h_J$", "Days ahead, 5% day model", f"{cfg.jump_horizon}"),
        ("$J$", "Size of a big daily move", f"{cfg.jump_size:.0%}"),
        ("$g$", "Safety gap before each test, in days", f"{cfg.embargo}"),
        ("", "Trading days before the first test", f"{cfg.min_train}"),
        ("", "Length of a test block, in days", f"{cfg.test_size}"),
        ("", "Training uses one day in every", f"{cfg.train_step}"),
        ("", "Start of the AI era", cfg.ai_era_from or "not used"),
        ("$q$", "Share of stocks flagged", f"{cfg.top_frac:.0%}"),
        ("$c$", "Trading cost a side", f"{cfg.cost_bps / 100:.2f}%"),
        (r"$t_{\min}$", "Pass mark, both monthly models", f"{cfg.min_tstat}"),
        (r"$t_{\min,J}$", "Pass mark, 5% day model", f"{cfg.jump_min_tstat}"),
        (r"$T_{\min}$", "Fewest test dates", f"{cfg.min_test_dates}"),
        ("$w$", "Weight of similarity to the watchlist", f"{cfg.interest_weight}"),
        ("", "Screener: least median daily trading", f"{cfg.min_dollar_vol / 1e6:.0f}M USD"),
        ("", r"Screener: highest $\sigma_{63}$", f"{cfg.max_vol:.0%}"),
        ("", r"Screener: deepest $DD_{252}$", f"{cfg.max_drawdown:.0%}"),
    ]
    return pd.DataFrame(rows, columns=["Symbol", "Setting", "Value"])


def _sections() -> dict[str, str]:
    """The text under each second-level heading of the file, by heading."""
    _, *parts = re.split(r"^## (.+)\n", EQUATIONS_FILE.read_text(encoding="utf-8"), flags=re.M)
    return dict(zip(parts[::2], parts[1::2], strict=True))


def render(view: View) -> None:
    sections = _sections()
    for tab, (name, text) in zip(st.tabs(list(sections)), sections.items(), strict=True):
        with tab:
            st.markdown(text)
            if name == SETTINGS_TAB:
                st.markdown("**Settings:** the values behind the data now on screen.")
                table = _settings(loading.CONFIGS[view.data.source])
                st.table(table, hide_index=True, width="content", alt="Model and test settings")
