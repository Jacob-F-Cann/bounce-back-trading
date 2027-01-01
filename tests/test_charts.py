import html
import re

import numpy as np
import pandas as pd
import pytest

from stockrec import diagnostics, views
from stockrec.synthetic import BENCHMARK, make_prices
from ui import charts
from ui.theme import SUBTITLE_WIDTH, TOKENS

PRICES = make_prices("noise", n_tickers=26, n_days=400)
CLOSE = views.close_table(PRICES, BENCHMARK)
STOCKS = [c for c in CLOSE.columns if c != BENCHMARK]
INDEX = pd.Index(STOCKS, name="ticker")
TABLE = pd.DataFrame(
    {
        "group": ["AI group" if i < 8 else "Rest" for i in range(len(STOCKS))],
        "ret": np.linspace(-0.4, 0.6, len(STOCKS)),
        "size": np.linspace(1e7, 9e8, len(STOCKS)),
        "vol_63": np.linspace(0.2, 0.9, len(STOCKS)),
        "mom_12_1": np.linspace(-0.5, 1.5, len(STOCKS)),
        "dollar_vol_21": np.linspace(1e7, 9e8, len(STOCKS)),
        "warnings": ["high volatility" if i % 7 == 0 else "" for i in range(len(STOCKS))],
        "in_watchlist": [i < 2 for i in range(len(STOCKS))],
    },
    index=INDEX,
)
BARS = PRICES.xs("SYN_001", level="ticker")
AVERAGES = pd.DataFrame({f"SMA {n}": BARS["close"].rolling(n).mean() for n in (20, 50, 200)})
BARS = BARS.assign(drawdown=views.drawdown(BARS["close"]))
CONE = views.spread_cone(BARS["close"])
EARNINGS = pd.DataFrame(
    {
        "date": [BARS.index[-100], BARS.index[-1] + pd.Timedelta(days=7), pd.Timestamp("1999-1-1")],
        "estimated": [False, True, False],
    }
)
FIFTHS = pd.DataFrame(
    {"n": [9] * 5, "high_vol": [0.1] * 5, "dropped": [0.02, 0.05, np.nan, 0.2, 0.3]},
    index=pd.Index(range(1, 6), name="fifth"),
)
BY_DATE = pd.DataFrame(
    {
        f"ic_{n}": np.sin(np.arange(30) + i) / 10
        for i, n in enumerate(["model", "momentum", "screen"])
    },
    index=BARS.index[::10][:30],
)
NEWS = pd.DataFrame(
    {
        "published": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"], utc=True),
        "title": ["<b>& up", "down " * 40, "flat"],
        "score": [0.5, -0.5, 0.0],
    }
)
RATES = pd.Series({"Model": 0.4, "3-month volatility": 0.35, "1-year volatility": 0.3})
FINGERPRINT = pd.Series({"ret_21": 80.0, "rsi_14": 10.0, "new_feature": 50.0})
CORR = views.cluster_corr(CLOSE, STOCKS[:12], BENCHMARK)
SCORED = pd.DataFrame(
    {"model": np.tile(np.linspace(0, 1, 100), 5), "rule": np.tile(np.linspace(1, 0, 100), 5)},
    index=pd.MultiIndex.from_product([BARS.index[:5], range(100)], names=["date", "ticker"]),
)
SCORED["hit"] = (np.arange(500) % 100 > 60).astype(float)
SWEEP = diagnostics.threshold_sweep(SCORED, "hit", ["model", "rule"])
SCORER_LABELS = {"model": "Model", "rule": "Rule"}
SHAP = pd.DataFrame({"a": np.linspace(-1, 1, 26), "b": 0.0}, index=INDEX)
SHAP_RANKS = SHAP / 2
SHAP_NAMES = {"a": "First", "b": "Second"}
LEARNED = pd.DataFrame([[0.1, 0.2], [0.6, 0.3]], index=[0, 100], columns=[0, 30])
TRIES = pd.DataFrame(
    {"auc": [0.84, 0.845, 0.51, 0.83]},
    index=pd.MultiIndex.from_tuples(
        [("Trees", "a"), ("Trees", "b"), ("Network", "c"), ("Network", "d")],
        names=["approach", "name"],
    ),
)

BUILDERS = {
    "roc": (lambda d, **k: charts.roc(d, SCORER_LABELS, **k), SWEEP),
    "precision_recall": (
        lambda d, **k: charts.precision_recall(d, 0.4, SCORER_LABELS, **k),
        SWEEP,
    ),
    "calibration": (charts.calibration, diagnostics.calibration(SCORED["model"], SCORED["hit"])),
    "shap_beeswarm": (
        lambda d, **k: charts.shap_beeswarm(d, SHAP_RANKS, SHAP_NAMES, "One dot.", **k),
        SHAP,
    ),
    "shap_scatter": (
        lambda d, **k: charts.shap_scatter(
            d["a"], SHAP_RANKS["a"], SHAP_RANKS["b"], "first", "second", **k
        ),
        SHAP,
    ),
    "shap_waterfall": (
        lambda d, **k: charts.shap_waterfall(d, "AAA: model", **k),
        views.probability_steps(-1.0, pd.Series({"a": 0.5, "b": -0.2})),
    ),
    "treemap": (lambda d, **k: charts.treemap(d, "1-month", **k), TABLE),
    "price": (lambda d, **k: charts.price(d, AVERAGES, CONE, EARNINGS, **k), BARS),
    "weekly": (lambda d, **k: charts.price(d, AVERAGES, CONE, weekly=True, **k), BARS),
    "lines": (
        lambda d, **k: charts.lines(d, "T", "s", BENCHMARK, **k),
        CLOSE[[*STOCKS[:4], BENCHMARK]],
    ),
    "scatter": (charts.scatter, TABLE),
    "fingerprint": (charts.fingerprint, FINGERPRINT),
    "heatmap": (charts.heatmap, CORR),
    "risk_fifths": (lambda d, **k: charts.risk_fifths(d, 4, **k), FIFTHS),
    "earnings_moves": (
        charts.earnings_moves,
        pd.DataFrame(
            {"size": [0.08, 0.02], "usual": [0.05, 0.04], "beat": [True, False]}, BARS.index[:2]
        ),
    ),
    "ic_history": (charts.ic_history, BY_DATE),
    "hit_rates": (lambda d, **k: charts.hit_rates(d, 0.2, "T", "s", **k), RATES),
    "range_shares": (
        lambda d, **k: charts.range_shares(d, 0.8, "T", **k),
        pd.DataFrame({"Rule": [0.77, 0.84], "Model": [0.80, 0.81]}, ["Calm", "Volatile"]),
    ),
    "news_tone": (charts.news_tone, NEWS),
    "dependence": (
        charts.dependence,
        pd.DataFrame(
            {
                "ticker": ["AAA", "AAA", "BBB", "BBB"],
                "yardstick": ["Market", "Gold"] * 2,
                "per_point": [1.0, 0.1, -3.0, 0.2],
                "low": [0.5, -0.1, -4.0, -0.2],
                "high": [1.5, 0.3, -2.0, 0.6],
                "clear": [True, False, True, False],
                "usual_week": [0.02, 0.003, -0.06, 0.006],
            }
        ),
    ),
    "learned_map": (lambda d, **k: charts.learned_map(d, "T", "s", **k), LEARNED),
    "learned_maps": (charts.learned_maps, pd.concat({"Truth": LEARNED, "Linear": LEARNED})),
    "learned_curve": (
        lambda d, **k: charts.learned_curve(d, "Main", "T", **k),
        pd.DataFrame({"Main": [0.7, 0.2], "Truth": [0.6, 0.1], "Tree 1": [0.9, 0.3]}),
    ),
    "search_tries": (lambda d, **k: charts.search_tries(d, 0.83, **k), TRIES),
    "input_gains": (charts.input_gains, pd.Series({"Reports": 0.004, "Volume": -0.001})),
    "daily_moves": (
        charts.daily_moves,
        pd.DataFrame({"change": [0.05, -0.01], "times_usual": [2.5, -0.4]}, ["AAA", "BBB"]),
    ),
}


def font_sizes(node, key=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "size" and "font" in key:
                yield from np.atleast_1d(v)
            yield from font_sizes(v, k)
    elif isinstance(node, list | tuple):
        for v in node:
            yield from font_sizes(v, key)


def heading(fig):
    """The lines of the heading, without their styling."""
    text = fig.layout.template.layout.title.text
    return [html.unescape(re.sub(r"<[^>]+>", "", line)) for line in text.split("<br>")]


def stamps(fig):
    return heading(fig).count("SYNTHETIC DATA")


@pytest.mark.parametrize("mode", TOKENS)
@pytest.mark.parametrize("name", BUILDERS)
def test_builder(name, mode):
    build, data = BUILDERS[name]
    before = data.copy()
    fig = build(data, mode=mode, synthetic=True)
    assert min(font_sizes(fig.to_dict())) >= 12
    assert stamps(fig) == 1 and stamps(build(data, mode=mode)) == 0
    assert heading(fig)[0] == "SYNTHETIC DATA"  # on its own line, so nothing can cover it
    assert max(map(len, heading(fig))) <= SUBTITLE_WIDTH
    assert len(fig.data) > 0 and not any(t.type.endswith("gl") for t in fig.data)
    assert before.equals(data)


@pytest.mark.parametrize("name", BUILDERS)
def test_empty_and_all_nan(name):
    build, data = BUILDERS[name]
    blank = data.iloc[0:0]
    if name == "news_tone":
        nans = data.assign(score=np.nan)
    elif name == "treemap":
        nans = data.assign(ret=np.nan)
    elif name == "scatter":
        nans = data.assign(vol_63=np.nan)
    elif name == "dependence":
        nans = data.assign(usual_week=np.nan)
    else:
        nans = data * np.nan
    for case in (blank, nans):
        fig = build(case, synthetic=True)
        assert not fig.data and stamps(fig) == 1 and len(fig.layout.annotations) == 1


def test_untrusted_titles_are_escaped_and_wrapped():
    fig = charts.news_tone(NEWS)
    notes = [n for t in fig.data if t.hovertext for n in t.hovertext]
    assert "&lt;b&gt;&amp; up" in notes
    assert any("<br>" in n for n in notes) and not any("<b>" in n for n in notes)
    assert (
        "&lt;b&gt;&amp;"
        in charts.lines(CLOSE[STOCKS[:1]], "<b>&", "s").layout.template.layout.title.text
    )


def test_limits():
    with pytest.raises(ValueError):
        charts.lines(CLOSE[STOCKS[:5]], "T", "s")
    with pytest.raises(ValueError):
        charts.heatmap(pd.DataFrame(np.eye(25)))


def luminance(colour):
    parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_treemap_ink_contrast_and_missing_values(mode):
    table = TABLE.copy()
    table.iloc[0, table.columns.get_loc("ret")] = np.nan
    table.iloc[1, table.columns.get_loc("size")] = 0
    tree = charts.treemap(table, "1-month", mode=mode).data[0]
    for fill, ink in zip(tree.marker.colors, tree.textfont.color, strict=True):
        light, dark = sorted([luminance(fill), luminance(ink)], reverse=True)
        assert (light + 0.05) / (dark + 0.05) >= 4.5
    assert STOCKS[0] in tree.ids and STOCKS[1] not in tree.ids
    assert tree.customdata[list(tree.ids).index(STOCKS[0])][0] == "no data"


def test_price_panes_cone_and_earnings():
    fig = charts.price(BARS, AVERAGES, CONE, EARNINGS)
    assert {t.yaxis or "y" for t in fig.data} == {"y", "y2", "y3"}
    days = fig.layout.xaxis.categoryarray
    assert len(days) == len(BARS) + 21 and all(re.fullmatch(r"\d{4}-\d\d-\d\d", d) for d in days)
    marks = next(t for t in fig.data if t.name == "Earnings")
    assert len(marks.x) == 2 and list(marks.marker.symbol) == ["triangle-up", "triangle-up-open"]
    weekly = charts.price(views.weekly_bars(BARS).assign(drawdown=0.0), AVERAGES, CONE, weekly=True)
    assert len(weekly.layout.xaxis.categoryarray) == len(views.weekly_bars(BARS)) + 5


def test_valuation_charts():
    values = pd.Series({"Bear": -2.0, "Base": 12.0, "Bull": np.nan})
    assert list(charts.scenario_values(values, 10.0).data[0].text) == ["-$2.00", "$12.00"]
    curve = pd.Series([5.0, 10.0, 90.0], index=[-0.1, 0.0, 0.3])
    fig = charts.value_by_growth(curve, 10.0, [0.0])
    assert fig.layout.xaxis.range == (-0.1, 0.0) and fig.data[1].text == ("<b>0.0%</b>",)
    grid = pd.DataFrame([[5.0, np.nan]], index=[0.08], columns=[0.02, 0.03])
    fig = charts.value_grid(grid, 10.0, synthetic=True)
    assert "$5.00" in [note.text for note in fig.layout.annotations] and stamps(fig) == 1
    for empty in (
        charts.scenario_values(values[:0], 10.0),
        charts.value_by_growth(curve[:0], 10.0, []),
        charts.value_grid(grid[:0], 10.0),
    ):
        assert not empty.data and empty.layout.annotations


def test_search_tries_puts_the_best_on_top_and_counts_what_it_hides():
    fig = charts.search_tries(TRIES, 0.83)
    network, trees = fig.layout.yaxis.ticktext
    assert "Network" in network and "0.8300" in network
    assert "Trees" in trees and "0.8450" in trees
    assert "1 tries under 0.80" in fig.layout.template.layout.title.text
