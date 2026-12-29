"""The sidebar's light or dark switch and colour scheme, applied to Streamlit's own theme."""

import streamlit as st
from streamlit import config

from ui.theme import SCHEMES, TOKENS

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


def picker() -> str:
    """Draw the controls and return the chosen key of TOKENS. The URL remembers the choice."""
    # Streamlit reports the old theme just after a switch, so only its first answer is used.
    st.session_state.setdefault("starts_dark", st.context.theme.type == "dark")
    with st.sidebar:
        dark = st.toggle(
            "Dark mode", st.session_state["starts_dark"], key="dark", bind="query-params"
        )
        scheme = st.segmented_control(
            "Colour scheme",
            list(SCHEMES),
            default="Teal",
            required=True,
            key="scheme",
            bind="query-params",
        )
    return SCHEMES[scheme]["dark" if dark else "light"]


def theme_options(mode: str) -> dict:
    """The Streamlit theme settings for a key of TOKENS."""
    tokens = TOKENS[mode]
    main = {f"theme.{option}": tokens[name] for option, name in MAIN_OPTIONS.items()}
    sidebar = {f"theme.sidebar.{option}": tokens[name] for option, name in SIDEBAR_OPTIONS.items()}
    return {"theme.base": tokens["base"]} | main | sidebar


def apply(mode: str) -> bool:
    """Set Streamlit's theme. True if it changed: the browser gets it on the next rerun.

    st.set_option refuses theme settings, so this uses Streamlit's internal config. The theme
    belongs to the server, not the browser tab. With several visitors, each run sets its own
    visitor's colours again and reruns if another visitor had changed them.
    """
    # The light and dark sections of config.toml would override the chosen colours.
    sections = ("theme.light.", "theme.dark.")
    cleared = {name: None for name in config.get_config_options() if name.startswith(sections)}
    wanted = cleared | theme_options(mode)
    changed = {name: value for name, value in wanted.items() if config.get_option(name) != value}
    for name, value in changed.items():
        config.set_option(name, value)
    return bool(changed)
