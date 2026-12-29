import tomllib
from pathlib import Path

import plotly.graph_objects as go
import pytest
from streamlit import config

from ui.theme import CONFIG, TOKENS, finish

TOML = tomllib.loads((Path(__file__).parents[1] / ".streamlit/config.toml").read_text())
KEYS = {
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


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_config_colours_equal_tokens(mode):
    section = dict(TOML["theme"][mode])
    sidebar = section.pop("sidebar")
    assert section == {key: TOKENS[mode][name] for key, name in KEYS.items()}
    assert sidebar == {
        "backgroundColor": TOKENS[mode]["surface"],
        "secondaryBackgroundColor": TOKENS[mode]["raised"],
    }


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
