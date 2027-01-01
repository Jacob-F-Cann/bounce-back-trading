import tomllib
from pathlib import Path

import plotly.graph_objects as go
import pytest
from streamlit import config

from ui import appearance
from ui.theme import CONFIG, LINE, SCHEMES, TOKENS, finish

TOML = tomllib.loads((Path(__file__).parents[1] / ".streamlit/config.toml").read_text())


def test_config_starts_with_the_default_look():
    mode = SCHEMES[appearance.STARTING_SCHEME]["dark" if appearance.STARTS_DARK else "light"]
    assert mode == "blue_dark"
    for option, value in appearance.theme_options(mode, appearance.STARTING_SIZE).items():
        section = TOML
        for key in option.split("."):
            section = section[key]
        assert section == value


def test_schemes_cover_every_palette():
    looks = [(base, mode) for scheme in SCHEMES.values() for base, mode in scheme.items()]
    assert sorted(mode for _, mode in looks) == sorted(TOKENS)
    for base, mode in looks:
        assert TOKENS[mode]["base"] == base and TOKENS[mode].keys() == TOKENS["light"].keys()
        assert set(appearance.theme_options(mode, "Large")) <= set(config.get_config_options())


def contrast(first, second):
    def luminance(colour):
        parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        linear = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    dark, light = sorted([luminance(first), luminance(second)])
    return (light + 0.05) / (dark + 0.05)


@pytest.mark.parametrize("mode", TOKENS)
def test_colours_are_readable(mode):
    tokens = TOKENS[mode]
    for background in ("page", "surface", "raised"):
        for text in ("ink", "muted"):
            assert contrast(tokens[text], tokens[background]) >= 4.5, (text, background)
    for colour in (*tokens["series"], tokens["accent"], tokens["up"], tokens["down"]):
        assert contrast(colour, tokens["surface"]) >= 3, colour


def test_config_keys_exist():
    def keys(table, prefix):
        for key, value in table.items():
            if isinstance(value, dict):
                yield from keys(value, f"{prefix}{key}.")
            else:
                yield prefix + key

    assert set(keys(TOML, "")) <= set(config.get_config_options())


def test_finish_stamp_and_settings():
    fig = finish(go.Figure(go.Scatter(y=[1, 2])), "dark", "T <b>&", synthetic=True)
    assert "T &lt;b&gt;&amp;" in fig.layout.template.layout.title.text
    assert fig.layout.template.layout.title.text.count("SYNTHETIC DATA") == 1
    assert fig.layout.template.layout.paper_bgcolor == TOKENS["dark"]["surface"]
    plain = finish(go.Figure(), "light", "T")
    assert "SYNTHETIC" not in plain.layout.template.layout.title.text
    assert CONFIG["toImageButtonOptions"]["scale"] == 3 and not CONFIG["displaylogo"]


def test_a_longer_heading_gets_more_room():
    short = finish(go.Figure(), "light", "T", "s", height=300)
    assert (short.layout.height, short.layout.margin.t) == (300, 64)
    long = finish(go.Figure(), "light", "word " * 12, "word " * 20, synthetic=True, height=300)
    lines = long.layout.template.layout.title.text.count("<br>") + 1
    assert lines == 5  # the tag, two lines of title and two of subtitle
    added = LINE * (lines - 2)
    assert (long.layout.height, long.layout.margin.t) == (300 + added, 64 + added)
    own = go.Figure(layout={"margin": {"t": 100}})
    assert finish(own, "light", "T", synthetic=True).layout.margin.t == 100
