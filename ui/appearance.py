"""The sidebar's colours, text size and explanations, applied to Streamlit's own theme."""

from typing import NamedTuple

import streamlit as st
from streamlit import config

from ui.theme import SCHEMES, TOKENS

# How the app first looks. The colours in .streamlit/config.toml match, so nothing flashes.
STARTS_DARK = True
STARTING_SCHEME = "Blue"
STARTING_SIZE = "Medium"
TEXT_SIZES = {"Small": 14, "Medium": 16, "Large": 18}  # pixels
# Streamlit theme option -> token.
MAIN_OPTIONS = {
    "primaryColor": "accent",
    "backgroundColor": "page",
    "secondaryBackgroundColor": "raised",
    "textColor": "ink",
    "borderColor": "grid",
    "blueColor": "up",
    "orangeColor": "down",
    "yellowColor": "warn_mark",
    "chartCategoricalColors": "series",
}
SIDEBAR_OPTIONS = {"backgroundColor": "surface", "secondaryBackgroundColor": "raised"}


class Look(NamedTuple):
    mode: str  # key of TOKENS
    text_size: str  # key of TEXT_SIZES
    explain: bool  # whether pages show their introductions


def picker() -> Look:
    """Draw the controls and return the choices. The URL remembers them."""
    with st.expander("Appearance", icon=":material/palette:"):
        dark = st.toggle("Dark mode", STARTS_DARK, key="dark", bind="query-params")
        scheme = st.segmented_control(
            "Colour scheme",
            list(SCHEMES),
            default=STARTING_SCHEME,
            required=True,
            key="scheme",
            bind="query-params",
        )
        text_size = st.segmented_control(
            "Text size",
            list(TEXT_SIZES),
            default=STARTING_SIZE,
            required=True,
            key="text",
            bind="query-params",
        )
        explain = st.toggle(
            "Explanations",
            True,
            key="explain",
            bind="query-params",
            help="The guide on the Market page and the sentence under each page's title.",
        )
    return Look(SCHEMES[scheme]["dark" if dark else "light"], text_size, explain)


def theme_options(mode: str, text_size: str) -> dict:
    """The Streamlit theme settings for a key of TOKENS and one of TEXT_SIZES."""
    tokens = TOKENS[mode]
    main = {f"theme.{option}": tokens[name] for option, name in MAIN_OPTIONS.items()}
    sidebar = {f"theme.sidebar.{option}": tokens[name] for option, name in SIDEBAR_OPTIONS.items()}
    fixed = {"theme.base": tokens["base"], "theme.baseFontSize": TEXT_SIZES[text_size]}
    return fixed | main | sidebar


def apply(look: Look) -> bool:
    """Set Streamlit's theme. True if it changed: the browser gets it on the next rerun.

    st.set_option refuses theme settings, so this uses Streamlit's internal config. The theme
    belongs to the server, not the browser tab. With several visitors, each run sets its own
    visitor's colours again and reruns if another visitor had changed them.
    """
    wanted = theme_options(look.mode, look.text_size)
    changed = {name: value for name, value in wanted.items() if config.get_option(name) != value}
    for name, value in changed.items():
        config.set_option(name, value)
    return bool(changed)
