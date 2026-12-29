"""The page's CSS: layout, cards and the narrow-screen rules."""

from ui.theme import TOKENS


def page_css(mode: str) -> str:
    # The space at the top clears the toolbar that Streamlit Community Cloud adds.
    tokens = TOKENS[mode]
    return f"""<style>
[data-testid="stMainBlockContainer"] {{max-width:1400px; padding-top:4.75rem}}
[data-testid="stPlotlyChart"], [data-testid="stMetric"], [class*="st-key-card"] {{
background:{tokens["surface"]}; border:1px solid {tokens["grid"]};
border-radius:14px; overflow:hidden}}
[data-testid="stMetric"] {{padding:12px 16px}}
[class*="st-key-card"] {{padding:16px 18px}}
[class*="st-key-card"] [data-testid="stMetric"] {{border:0; padding:0}}
[class*="st-key-figures"] [data-testid="stElementContainer"] {{flex:1 1 140px}}
.st-key-tiles > div {{flex:1 1 220px; max-width:460px}}
@media (max-width:1100px) {{[data-testid="stColumn"] {{min-width:100%}}}}
</style>"""
