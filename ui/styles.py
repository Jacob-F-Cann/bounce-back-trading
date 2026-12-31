"""The page's CSS: layout, cards and the narrow-screen rules."""

from ui.theme import TOKENS


def page_css(mode: str) -> str:
    # The space at the top clears the toolbar that Streamlit Community Cloud adds.
    tokens = TOKENS[mode]
    return f"""<style>
[data-testid="stMainBlockContainer"] {{
max-width:1400px; padding:4.25rem clamp(1rem, 3vw, 3rem) 4rem}}
[data-testid="stPlotlyChart"], [data-testid="stMetric"], [class*="st-key-card"] {{
background:{tokens["surface"]}; border:1px solid {tokens["grid"]};
border-radius:12px; overflow:hidden}}
[data-testid="stMetric"] {{padding:12px 16px}}
[data-testid="stMetricLabel"] {{color:{tokens["muted"]}}}
[data-testid="stMetricValue"] {{font-variant-numeric:tabular-nums}}
[class*="st-key-card"] {{padding:16px 18px; height:100%}}
[class*="st-key-card"] [data-testid="stMetric"] {{border:0; padding:0}}
[class*="st-key-card_tile"] {{justify-content:space-between}}
[class*="st-key-card_tile"]:hover {{border-color:{tokens["accent"]}}}
[class*="st-key-figures"] [data-testid="stElementContainer"] {{flex:1 1 140px}}
.st-key-tiles, .st-key-questions {{
display:grid; grid-template-columns:repeat(auto-fill, minmax(290px, 1fr))}}
.st-key-tiles > *, .st-key-questions > * {{height:100%}}
[class*="st-key-watch_"] [data-tag] {{
background:{tokens["raised"]}; color:{tokens["ink"]}; border:1px solid {tokens["axis"]}}}
[class*="st-key-watch_"] [data-tag] button {{color:{tokens["muted"]}}}
@media (max-width:1100px) {{[data-testid="stColumn"] {{min-width:100%}}}}
</style>"""
