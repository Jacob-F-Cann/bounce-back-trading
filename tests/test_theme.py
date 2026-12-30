import tomllib
from pathlib import Path

import plotly.graph_objects as go
import pytest
from streamlit import config

from ui import appearance
from ui.theme import CONFIG, SCHEMES, TOKENS, finish

TOML = tomllib.loads((Path(__file__).parents[1] / ".streamlit/config.toml").read_text())


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_config_colours_equal_tokens(mode):
    section = dict(TOML["theme"][mode])
    sidebar = section.pop("sidebar")
    assert section == {key: TOKENS[mode][name] for key, name in appearance.MAIN_OPTIONS.items()}
    assert sidebar == {
        "backgroundColor": TOKENS[mode]["surface"],
        "secondaryBackgroundColor": TOKENS[mode]["raised"],
    }


def test_schemes_cover_every_palette():
    looks = [(base, mode) for scheme in SCHEMES.values() for base, mode in scheme.items()]
    assert sorted(mode for _, mode in looks) == sorted(TOKENS)
    for base, mode in looks:
        assert TOKENS[mode]["base"] == base and TOKENS[mode].keys() == TOKENS["light"].keys()
        assert set(appearance.theme_options(mode)) <= set(config.get_config_options())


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
    assert "base" not in TOML["theme"]


def test_finish_stamp_and_settings():
    fig = finish(go.Figure(go.Scatter(y=[1, 2])), "dark", "T <b>&", synthetic=True)
    assert "T &lt;b&gt;&amp;" in fig.layout.template.layout.title.text
    assert [a.text for a in fig.layout.annotations] == ["SYNTHETIC DATA"]
    assert fig.layout.template.layout.paper_bgcolor == TOKENS["dark"]["surface"]
    assert not finish(go.Figure(), "light", "T").layout.annotations
    assert CONFIG["toImageButtonOptions"]["scale"] == 3 and not CONFIG["displaylogo"]
