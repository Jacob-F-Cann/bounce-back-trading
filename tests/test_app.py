import re
import socket
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit import config
from streamlit.material_icon_names import ALL_MATERIAL_ICONS
from streamlit.testing.v1 import AppTest

from app_pages import loading, models, saving, selected_stock, visualizations
from stockrec import (
    data,
    demo,
    earnings,
    exposure,
    finbert,
    jump,
    news,
    recommend,
    risk,
    sec_accounts,
    synthetic,
)
from ui.theme import TOKENS

APP = str(Path(__file__).parents[1] / "app.py")
PAGES = [
    "Market",
    "Today",
    "Watchlist",
    "Screener",
    "Stock",
    "Compare",
    "Valuation",
    "Models",
    "Visualizations",
    "Evidence",
]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("the app tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)


@pytest.fixture(autouse=True)
def no_saved_analysis(monkeypatch, tmp_path):
    monkeypatch.setattr(loading, "ANALYSIS_FILE", tmp_path / "analysis.pickle")


@pytest.fixture(autouse=True)
def theme_restored():
    """The app sets Streamlit's theme for the whole process, so put it back."""
    before = {k: config.get_option(k) for k in config.get_config_options() if "theme." in k}
    yield
    for name, value in before.items():
        config.set_option(name, value)


@pytest.fixture
def fresh():
    """For tests that change what is loaded: cached results must not leak in or out."""
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def real(monkeypatch, fresh, tmp_path):
    """The real-price path on the viewer's own computer, with fake loaders and temporary
    database. Returns what analyse was given."""
    prices = synthetic.make_prices("jump", n_tickers=15)
    names = {"SYN_MKT": "SPY", "SYN_001": "AAPL", "SYN_002": "MSFT", "SYN_003": "COST"}
    prices = prices.rename(index=names, level="ticker").sort_index()
    filed = synthetic.make_earnings(prices.rename(index={"SPY": "SYN_MKT"}, level="ticker"))
    seen, analyse = {}, recommend.analyse

    def spy(loaded, cfg, source, earnings=None, past=None):
        dates, tickers = (loaded.index.get_level_values(level) for level in ("date", "ticker"))
        seen.update(first=dates.min(), source=source, tickers=set(tickers))
        return analyse(loaded, cfg, source, earnings, past)

    monkeypatch.setattr(data, "load_prices", lambda *a, **k: prices)
    monkeypatch.setattr(earnings, "read_earnings", lambda *a, **k: filed)
    monkeypatch.setattr(recommend, "analyse", spy)
    monkeypatch.setattr(sec_accounts, "fetch_accounts", lambda ticker: synthetic.make_accounts())
    monkeypatch.setattr(sec_accounts, "fetch_filings", lambda cik: sec_accounts.Filings({}, []))
    monkeypatch.setattr(news, "save_snapshot", lambda *a, **k: 0)
    monkeypatch.setattr(loading, "on_own_computer", lambda: True)
    monkeypatch.setattr(saving, "DATABASE", tmp_path / "saved.db")
    return seen


def start(page="Market", source=None):
    at = AppTest.from_file(APP, default_timeout=90)
    at.session_state["page"] = page
    if source:
        at.session_state["source"] = source
    return ok(at.run())


def ok(at):
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    return at


def texts(at):
    kinds = (at.markdown, at.caption, at.warning, at.info, at.subheader)
    return " ".join(str(e.value) for kind in kinds for e in kind)


def test_first_load():
    at = ok(AppTest.from_file(APP, default_timeout=90).run())
    assert "SYNTHETIC DATA" in at.warning[0].value
    assert len(at.get("plotly_chart")) >= 2
    assert {"Rising", "Frothy", "With a warning"} <= {m.label for m in at.metric}


@pytest.mark.parametrize("page", PAGES)
def test_every_page(page):
    at = start(page)
    assert "SYNTHETIC DATA" in at.warning[0].value
    assert at.get("plotly_chart")


def test_equations_page_has_every_section_and_the_settings_in_use():
    at = start("Equations")
    assert [tab.label for tab in at.tabs] == [
        "Symbols",
        "Inputs",
        "Models",
        "Testing",
        "Explanations and charts",
        "Valuation",
    ]
    for tab in at.tabs:
        text = " ".join(block.value for block in tab.markdown)
        assert "**Assumptions" in text and "$$" in text
        assert text.count("$$") % 2 == 0
    settings = at.table[0].value.set_index("Setting")["Value"]
    cfg = loading.CONFIGS[loading.DEMO]
    assert settings["Days ahead, both monthly models"] == str(cfg.horizon)
    assert settings["Share of stocks flagged"] == f"{cfg.top_frac:.0%}"


def test_visualizations_page_explains_every_approach():
    at = start("Visualizations")
    assert "real prices from 2006 to 2017" in texts(at)
    for approach in visualizations.APPROACHES:
        at.segmented_control(key="approach").set_value(approach)
        ok(at.run())
        assert len(at.get("plotly_chart")) == 2
        assert "flowchart" in texts(at)
        assert "does not use them" in texts(at)
        assert "Best AUC" in {metric.label for metric in at.metric}


def test_visualizations_page_shows_both_searches():
    at = start("Visualizations")
    before = texts(at)
    at.segmented_control(key="searched").set_value("High volatility")
    ok(at.run())
    assert "swing most over the next month" in texts(at) and texts(at) != before
    assert len(at.get("plotly_chart")) == 3 and "does not use them" in texts(at)
    at.segmented_control(key="approach").set_value("Blend")
    shown = {metric.label: metric.value for metric in ok(at.run()).metric}
    assert shown["Best AUC"] == "0.9024" and shown["App's model now"] == "0.8873"


def test_visualizations_slider_changes_what_was_learned():
    at = start("Visualizations")
    at.segmented_control(key="approach").set_value("Boosted trees")
    slider = ok(at.run()).select_slider(key="stage_Boosted trees")
    assert slider.value == 150
    before = at.get("plotly_chart")[0].proto.spec
    ok(slider.set_value(1).run())
    assert at.get("plotly_chart")[0].proto.spec != before


@pytest.mark.parametrize("model, charts", [("5% day", 9), ("High volatility", 5)])
def test_models_page(model, charts):
    at = start("Models")
    at.session_state["model"] = model
    assert len(ok(at.run()).get("plotly_chart")) == charts
    shown = {m.label: m.value for m in at.metric}
    analysis = loading.analyse(loading.DEMO, ())[0]
    auc = (analysis.jump if model == "5% day" else analysis.risk).summary["auc"]
    assert shown["Model AUC"] == f"{auc['model']:.3f}"
    assert shown["Best simple rule"] == f"{auc.drop('model').max():.3f}"


def test_every_model_is_explained():
    analysis = loading.analyse(loading.DEMO, ())[0]
    used = {
        "5% day": analysis.jump.reliable,
        "High volatility": analysis.risk.reliable,
        "Beats the market": analysis.prob is not None,
    }
    assert set(used) == set(models.MODELS) and len(set(used.values())) == 2  # some of each
    at = start("Models")
    for model in models.MODELS:
        at.session_state["model"] = model
        said = texts(ok(at.run()))
        assert ("weighted sum" in said) == (model != "5% day")
        assert ("does not use this model" in said) == (not used[model])


def test_models_page_compares_with_every_rule():
    assert set(models.MODELS["5% day"].scorers) == {"model", *jump.RULES}
    assert set(models.MODELS["High volatility"].scorers) == {"model", *risk.RULES}


def test_market_explains_the_app():
    said = texts(start())
    assert "Bounce Back Trading" in said
    assert "three questions" in said and "best simple rule" in said
    assert "No reliable edge" in said


def test_stock_page_shows_the_chance_and_the_ranking_agrees():
    at = start("Stock")
    shown = {m.label: m.value for m in at.metric}
    assert shown["Beats the market"] == "Can't tell"
    assert shown["High volatility next month"] == "Not proven"  # it failed its test here
    ticker = at.selectbox(key="ticker").value
    assert "A typical stock has a" in texts(at)
    table = start("Screener").dataframe[0].value.set_index("ticker")
    assert "jump_prob" in table and "risk_prob" not in table
    assert shown["5% day next week"] == f"{table.loc[ticker, 'jump_prob']:.0f}%"


def test_evidence_has_three_verdicts():
    said = texts(start("Evidence"))
    for words in ("Returns", "Volatility", "5% days", "not flagged", "consistent but small"):
        assert words in said


def test_watchlist_reranks_without_refitting(monkeypatch):
    at = start("Screener")
    monkeypatch.setattr(recommend, "analyse", lambda *a, **k: pytest.fail("models refitted"))
    before = at.dataframe[0].value
    at.sidebar.multiselect[0].set_value(["MSFT"])
    after = ok(at.run()).dataframe[0].value
    assert list(before["ticker"]) != list(after["ticker"])
    at.sidebar.multiselect[0].set_value(["MSFT", "NOPE"])
    assert "NOPE: not in the loaded data" in texts(ok(at.run()))


def test_appearance_changes_page_and_charts_but_keeps_choices():
    at = start("Screener")
    assert config.get_option("theme.backgroundColor") == TOKENS["blue_dark"]["page"]
    at.sidebar.multiselect[0].set_value(["MSFT"])
    ok(at.run())
    at.session_state["scheme"] = "Plum"
    ok(at.run())
    colours = TOKENS["plum_dark"]
    assert config.get_option("theme.backgroundColor") == colours["page"]
    assert colours["surface"] in at.get("plotly_chart")[0].proto.spec
    ok(at.sidebar.toggle(key="dark").set_value(False).run())
    assert config.get_option("theme.backgroundColor") == TOKENS["plum_light"]["page"]
    assert at.sidebar.multiselect[0].value == ["MSFT"]
    assert at.session_state["page"] == "Screener"


def test_page_and_ticker_round_trip():
    at = start("Stock")
    at.selectbox(key="ticker").set_value("COST")
    ok(at.run())
    for page in ("Market", "Stock"):
        at.session_state["page"] = page
        ok(at.run())
    assert at.selectbox(key="ticker").value == "COST"


def named(at):
    """The stock named in the line beneath the menu."""
    return next(m.value for m in at.markdown if "candlestick_chart" in m.value)


def test_every_page_names_the_selected_stock_and_what_it_applies_to():
    pages = [*PAGES, "Equations"]
    assert set(selected_stock.APPLIES_TO) == set(pages)
    at = start("Stock")
    at.selectbox(key="ticker").set_value("COST")
    ok(at.run())
    for page in pages:
        at.session_state["page"] = page
        said = texts(ok(at.run()))
        assert "COST" in named(at), page
        applies = selected_stock.APPLIES_TO[page]
        if page == "Valuation":  # simulated prices have no accounts
            applies = "This page uses an invented example company instead."
        assert applies in said
    at.button(key="open_selected").click()
    ok(at.run())
    assert (at.session_state["page"], at.selectbox(key="ticker").value) == ("Stock", "COST")


def test_pages_share_the_selected_stock(real):
    for source, first, second, ticker in (
        ("Real prices", "Valuation", "Stock", "MSFT"),
        ("Simulated prices", "Models", "Stock", "COST"),
    ):
        at = start(first, source)
        assert at.selectbox(key="ticker").value in named(at)
        at.selectbox(key="ticker").set_value(ticker)
        ok(at.run())
        assert ticker in named(at)
        at.session_state["page"] = second
        assert ok(at.run()).selectbox(key="ticker").value == ticker


def test_models_page_does_not_explain_a_name_it_never_tested():
    at = start("Models")
    at.selectbox(key="ticker").set_value("GDX")
    assert "GDX is not among the stocks the models were tested on" in texts(ok(at.run()))


def test_a_link_selects_its_stock_on_every_page():
    for page in ("Market", "Stock"):
        at = AppTest.from_file(APP, default_timeout=90)
        at.query_params["page"], at.query_params["ticker"] = page, "COST"
        assert "COST" in named(ok(at.run()))
    at = AppTest.from_file(APP, default_timeout=90)
    at.query_params["ticker"] = "NOT A STOCK"
    assert "AAPL" in named(ok(at.run()))  # the first name on the starting watchlist


def test_find_a_stock_opens_it_from_any_page():
    at = start("Equations")
    at.selectbox(key="find").set_value("COST")
    ok(at.run())
    assert at.session_state["page"] == "Stock"
    assert at.selectbox(key="ticker").value == "COST"
    assert at.selectbox(key="find").value is None  # ready for the next search


def test_the_watchlist_can_be_switched_as_a_whole():
    at = start("Today")
    before = at.sidebar.multiselect[0].value
    at.sidebar.multiselect[0].set_value(["MSFT"])
    ok(at.run())
    for choice, expected in (("Empty", []), ("Starting list", before)):
        at.menu_button(key="watch_menu").click(choice)
        ok(at.run())
        assert at.sidebar.multiselect[0].value == expected
    assert "AI group" in at.menu_button(key="watch_menu").options


def test_sidebar_repeats_the_answers_and_opens_the_evidence():
    at = start()
    in_sidebar = " ".join(each.value for each in at.sidebar.markdown)
    for question in ("A 5% day", "A volatile month", "Ahead of the market"):
        assert question in in_sidebar
    at.button(key="see_evidence").click()
    ok(at.run())
    assert at.session_state["page"] == "Evidence"


def test_explanations_and_text_size():
    at = start()
    assert "New here? Start with this" in [each.label for each in at.expander]
    at.sidebar.toggle(key="explain").set_value(False)
    at.session_state["text"] = "Large"
    ok(at.run())
    assert "New here? Start with this" not in [each.label for each in at.expander]
    assert config.get_option("theme.baseFontSize") == 18


def test_every_page_has_its_own_known_icon():
    at = start()
    css = " ".join(each.proto.body for each in at.get("html"))
    icons = re.findall(r'nth-of-type\((\d+)\)::after \{content:"(\w+)"', css)
    pages = next(w for w in at.segmented_control if w.key == "page").options
    assert pages[0] == "Market"  # the address stays ?page=Stock, without an icon in it
    assert [int(place) for place, _ in icons] == list(range(1, len(pages) + 1))
    names = {name for _, name in icons}
    assert len(names) == len(pages) and names <= ALL_MATERIAL_ICONS


def test_open_from_market_tile():
    at = start()
    at.button(key="open_NVDA").click()
    ok(at.run())
    assert at.session_state["page"] == "Stock"
    assert at.selectbox(key="ticker").value == "NVDA"


def flags(monkeypatch, value):
    real_recommend = recommend.recommend

    def forced(*args, **kwargs):
        table = real_recommend(*args, **kwargs)
        table.loc["AAPL", ["risk_flag", "jump_flag"]] = value
        return table

    monkeypatch.setattr(recommend, "recommend", forced)


@pytest.mark.parametrize(
    "value, words",
    [
        (True, ["High volatility.", "5% day likely next week.", "says nothing about direction"]),
        (False, ["This does not mean low risk."]),
        (pd.NA, ["Not enough history to check."]),
    ],
)
def test_warnings(monkeypatch, fresh, value, words):
    flags(monkeypatch, value)
    said = texts(start("Stock"))
    for word in words:
        assert word in said
    assert ("From " in said) == (value is True)


def test_stock_page_describes_the_moves_around_earnings():
    at = start("Stock")
    ticker = at.selectbox(key="ticker").value
    assert f"How {ticker} moves around earnings" in [heading.value for heading in at.subheader]
    shown = {figure.label: figure.value for figure in at.metric}
    assert shown["Typical move"].endswith("%") and int(shown["Reports"]) >= 8
    assert "it says nothing about direction" in texts(at)
    at.selectbox(key="ticker").set_value(next(iter(demo.LINKED)))  # no filings of its own
    assert not any("earnings" in heading.value for heading in ok(at.run()).subheader)


def test_stock_page_says_when_there_are_too_few_reports(monkeypatch, fresh):
    filed = demo.make_earnings()
    few = filed.groupby("ticker").tail(3).reset_index(drop=True)
    monkeypatch.setattr(demo, "make_earnings", lambda: few)
    said = texts(start("Stock"))
    assert "Too few reports with prices: 3, and 8 needed." in said


def test_frothy_filter_and_no_match():
    at = start("Screener")
    total = len(at.dataframe[0].value)
    at.toggle(key="frothy").set_value(True)
    frothy = len(ok(at.run()).dataframe[0].value)
    assert 0 < frothy < total
    assert "no model here reliably" in texts(at)
    volatility = at.slider(key="vol_63_Simulated prices")
    volatility.set_value(volatility.min)
    assert "No names match" in texts(ok(at.run()))


def test_short_history(monkeypatch, fresh):
    make = demo.make_prices

    def short(*args, **kwargs):
        prices = make(*args, **kwargs)
        day, ticker = (prices.index.get_level_values(k) for k in ("date", "ticker"))
        return prices[(ticker != "AAPL") | (day >= "2026-11-01")]

    monkeypatch.setattr(demo, "make_prices", short)
    at = start("Stock")
    assert "Not enough history to check." in texts(at)
    at.session_state["page"] = "Compare"
    assert "too little" not in texts(ok(at.run()))


def test_real_path(real):
    for page in PAGES:
        at = start(page, "Real prices")
        assert "SYNTHETIC" not in texts(at)
    assert real["source"] == "yfinance"


def test_missing_ai_file(monkeypatch, real):
    exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda p: p.name != "ai_group.txt" and exists(p))
    assert (
        "add tickers, one per line, to ai_group.txt" in texts(start(source="Real prices")).lower()
    )


def test_bad_earnings_file(monkeypatch, real):
    def broken(*args, **kwargs):
        raise ValueError("need columns ticker,date")

    monkeypatch.setattr(earnings, "read_earnings", broken)
    at = start("Evidence", "Real prices")
    assert any("Earnings file ignored" in w.value for w in at.warning)
    assert "NOT TESTED" in texts(at)
    assert "Not tested" in texts(start("Models", "Real prices"))
    assert "needs earnings dates" in texts(start("Stock", "Real prices"))


@pytest.mark.parametrize("age, offered", [(5, False), (45, True), (None, True)])
def test_earnings_update_is_offered_by_the_newest_filing(monkeypatch, fresh, age, offered):
    days = [] if age is None else [pd.Timestamp.now().normalize() - pd.Timedelta(days=age)]
    filed = pd.DataFrame({"ticker": ["AAPL"] * len(days), "date": pd.to_datetime(days)})
    monkeypatch.setattr(earnings, "read_earnings", lambda *a, **k: filed)
    assert loading.earnings_need_update() == offered


def test_the_filing_dates_in_the_repository_cover_the_universe():
    filed = earnings.read_earnings(loading.EARNINGS_FILE)
    missing = set(data.read_tickers(loading.ROOT / "universe.txt")) - set(filed["ticker"])
    assert len(missing) <= 5, f"no filing dates for {sorted(missing)}: run stockrec update-earnings"


def test_news_failure_and_unsafe_link(monkeypatch, real):
    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(news, "fetch_headlines", fail)
    at = start("Stock", "Real prices")
    at.selectbox(key="ticker").set_value("AAPL")
    ok(at.run())
    fetch = next(b for b in at.button if b.label.startswith("Fetch headlines"))
    fetch.click()
    assert any("Headline fetch failed" in w.value for w in ok(at.run()).warning)

    now = pd.Timestamp.now(tz="UTC")
    rows = [("AAPL", now, "bad", "x", "javascript:alert(1)")]
    rows.append(("AAPL", now, "good", "x", "https://example.com/a"))
    found = pd.DataFrame(rows, columns=news.COLUMNS)
    monkeypatch.setattr(news, "fetch_headlines", lambda *a, **k: found)
    next(b for b in at.button if b.label.startswith("Fetch headlines")).click()
    table = ok(at.run()).dataframe[-1].value.set_index("title")
    assert pd.isna(table.loc["bad", "url"])
    assert table.loc["good", "url"] == "https://example.com/a"


@pytest.fixture
def saved(monkeypatch, tmp_path):
    """Send the database to a temporary folder, as if the app ran on the viewer's computer."""
    monkeypatch.setattr(saving, "DATABASE", tmp_path / "saved.db")
    monkeypatch.setattr(loading, "on_own_computer", lambda: True)
    return tmp_path


def rows(path, sql):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute(sql).fetchall()


def test_demo_data_is_never_saved(saved):
    start("Stock", loading.DEMO)
    assert not list(saved.iterdir())


def test_the_online_app_has_only_simulated_prices(monkeypatch, fresh, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("the online app tried to download something")

    monkeypatch.setattr("yfinance.download", forbidden)
    monkeypatch.setattr("yfinance.Ticker", forbidden)
    monkeypatch.setattr("urllib.request.urlopen", forbidden)
    monkeypatch.setattr(saving, "DATABASE", tmp_path / "saved.db")
    for page in PAGES:
        at = start(page)
        said = texts(at)
        assert "SYNTHETIC DATA: real company names, simulated prices" in said
        assert "SYN_" not in said and "Yahoo Finance" not in said
        assert "source" not in at.session_state  # there is nothing to choose
        labels = {button.label for button in at.button}
        assert not any(label.startswith(("Refresh", "Get earnings", "Fetch")) for label in labels)
    assert not list(tmp_path.iterdir())


def test_the_viewers_own_computer_opens_on_real_prices(real):
    at = start("Market")
    assert at.segmented_control(key="source").value == loading.REAL
    said = texts(at)
    assert "SYNTHETIC" not in said and "not affiliated with Yahoo" in said


def test_real_runs_and_choices_are_saved_once(real, saved):
    at = start("Stock", "Real prices")
    ok(at.run())
    path = saved / "saved.db"
    linked = rows(path, "SELECT model_run_id FROM screen_runs")
    assert linked == rows(path, "SELECT model_run_id FROM model_runs")
    assert len(linked) == 1
    assert len(rows(path, "SELECT * FROM selections")) == 1

    at.session_state["page"] = "Compare"
    ok(ok(at.run()).run())
    assert len(rows(path, "SELECT * FROM comparisons")) == 1

    at.session_state["page"] = "Screener"
    ok(at.run())
    assert rows(path, "SELECT * FROM filters") == []  # nothing is filtered yet
    ok(at.toggle(key="frothy").set_value(True).run())
    settings, matching = rows(path, "SELECT settings, n_matching FROM filters")[0]
    assert '"frothy_only": true' in settings
    assert matching == rows(path, "SELECT SUM(frothy) FROM screened_stocks")[0][0]


def test_watchlist_names_outside_the_universe_show_prices_only(real, monkeypatch):
    names, universe = (
        ["NEW.TO", "AAPL", "SPY"],
        tuple(data.read_tickers(loading.ROOT / "universe.txt")),
    )
    monkeypatch.setattr(loading, "read_ticker_lists", lambda source: (names, universe))
    fetch, asked = data.load_prices, []

    def load(tickers, *args, **kwargs):
        asked.append(tickers)
        prices = fetch()
        if "NEW.TO" not in tickers:
            return prices
        return prices.rename(index={"MSFT": "NEW.TO"}, level="ticker").sort_index()

    monkeypatch.setattr(data, "load_prices", load)
    at = start("Market", "Real prices")
    yardsticks = [ticker for ticker in exposure.YARDSTICKS.values() if ticker != "SPY"]
    assert asked == [list(universe), ["NEW.TO", *yardsticks]]
    assert "NEW.TO" not in real["tickers"]  # it never reached the models
    assert {"NEW.TO", "AAPL", "SPY"} <= {m.label for m in at.metric}
    assert "Prices only" in texts(at)

    at.session_state["page"], at.session_state["ticker"] = "Stock", "NEW.TO"
    ok(at.run())
    assert "no rank, chances or warnings" in texts(at)
    at.session_state["page"], at.session_state["compare"] = "Compare", ["NEW.TO", "SPY"]
    assert len(ok(at.run()).get("plotly_chart")) == 3
    at.session_state["page"] = "Valuation"
    ok(at.run())
    assert at.selectbox(key="ticker").value == "NEW.TO"  # the choice made on the Stock page
    assert "could not be put into US dollars" in texts(at)  # no exchange rate loaded
    at.session_state["page"] = "Screener"
    assert "NEW.TO" not in list(ok(at.run()).dataframe[0].value["ticker"])


def test_valuation_shows_the_worked_example_and_follows_the_inputs():
    at = start("Valuation")
    shown = {m.label: m.value for m in at.metric}
    assert (shown["Last price"], shown["Base value"]) == ("$15.00", "$19.29")
    assert (shown["Price assumes"], shown["Yearly return"]) == ("-2.1%", "8.2%")
    assert (shown["Yearly interest"], shown["Change in yearly cash"]) == ("$4.4M", "-$300,000")
    assert "None of it has been tested" in texts(at)

    cost = next(n for n in at.number_input if n.label.startswith("Cost of equity"))
    cost.set_value(8.5)
    assert {m.label: m.value for m in ok(at.run()).metric}["Base value"] == "$16.32"
    cost = next(n for n in at.number_input if n.label.startswith("Cost of equity"))
    cost.set_value(2.5)
    assert "at least 1 point above" in texts(ok(at.run()))


def test_valuation_refuses_a_bank_and_survives_a_failed_download(real, monkeypatch):
    bank = replace(
        synthetic.make_accounts(), sector="Financial Services", industry="Banks - Diversified"
    )
    monkeypatch.setattr(sec_accounts, "fetch_accounts", lambda ticker: bank)
    at = start("Valuation", "Real prices")
    assert "does not suit its industry (Banks - Diversified)" in texts(at)
    assert "Base value" not in {m.label for m in at.metric}

    def fail(ticker):
        raise OSError("offline")

    monkeypatch.setattr(sec_accounts, "fetch_accounts", fail)
    loading.load_accounts.clear()
    assert "offline" in texts(ok(at.run()))


def test_today_says_when_a_collection_was_missed(real, monkeypatch, tmp_path):
    log = tmp_path / "collections.csv"
    monkeypatch.setattr(loading, "COLLECTIONS_FILE", log)
    now = pd.Timestamp.now(tz="UTC")
    times = [now - pd.Timedelta(days=3), now - pd.Timedelta(days=2), now]
    pd.DataFrame({"collected_at": times}).to_csv(log, index=False)
    said = " ".join(w.value for w in start("Today", "Real prices").warning)
    assert "No headlines were collected on the evening of" in said and "," not in said.split(".")[0]
    pd.DataFrame({"collected_at": times[1:2] + [now - pd.Timedelta(days=1), now]}).to_csv(
        log, index=False
    )
    assert not any("collected" in w.value for w in start("Today", "Real prices").warning)


def test_watchlist_page_places_every_name(monkeypatch, fresh):
    at = start("Watchlist")
    said = texts(at)
    groups = at.table[0].value
    assert groups["Names"].tolist() == ["JPM, RY.TO", "GDX, GDXJ"]
    alone = said.split("**On their own:** ")[1].split(". No group")[0].split(", ")
    assert {"TSLA", "COIN"} <= set(alone)
    assert "Not measured" not in said

    make = demo.make_extra_prices

    def newly_listed(prices):
        extra = make(prices)
        day, ticker = (extra.index.get_level_values(k) for k in ("date", "ticker"))
        return extra[(ticker != "COIN") | (day >= "2026-10-01")]

    monkeypatch.setattr(demo, "make_extra_prices", newly_listed)
    ok(at.multiselect(key="watch_Simulated prices").set_value(["AAPL", "GDX", "COIN"]).run())
    assert "**Not measured:** COIN. Under a year" in texts(at)
    ok(at.multiselect(key="watch_Simulated prices").set_value(["AAPL", "COIN"]).run())
    assert "at least two names" in texts(at)


def test_watchlist_page_survives_missing_yardsticks(real):  # only SPY has prices here
    assert "No prices are loaded for: Tech, Gold" in texts(start("Watchlist", "Real prices"))


def test_compare_starts_again_when_the_source_changes(real):
    at = start("Compare")
    ok(at.segmented_control(key="source").set_value("Real prices").run())
    assert len(at.multiselect(key="compare").value) >= 2
    ok(at.multiselect(key="compare").set_value([]).run())
    assert at.multiselect(key="compare").value == []  # an empty choice is respected


def test_compare_in_canadian_dollars(monkeypatch):
    at = start("Compare")
    ok(at.multiselect(key="compare").set_value(["RY.TO", "GDX"]).run())
    before = {m.label: m.value for m in at.metric}
    ok(at.segmented_control(key="compare_currency").set_value("Canadian dollars").run())
    after = {m.label: m.value for m in at.metric}
    assert after["RY.TO"] == before["RY.TO"]
    assert after["GDX"] != before["GDX"]


def test_today_puts_the_most_unusual_move_first():
    at = start("Today")
    table = at.dataframe[0].value
    size = table["times_usual"].abs()
    assert size.is_monotonic_decreasing and len(table) == len(demo.STARTING_WATCHLIST) + len(
        demo.LINKED
    )
    assert "did not necessarily cause it" in texts(at)


@pytest.mark.parametrize("installed", [True, False])
def test_headlines_show_finbert_only_if_installed(monkeypatch, fresh, installed):
    def read(titles):
        return pd.DataFrame({"tone": [0.5] * len(titles)})

    monkeypatch.setattr(finbert, "is_installed", lambda: installed)
    monkeypatch.setattr(finbert, "score_titles", read)
    at = start("Stock")
    table = next(d.value for d in at.dataframe if "title" in d.value)
    assert ("finbert" in table) == installed == ("FinBERT" in texts(at))
    assert "score" in table


def test_a_failed_save_does_not_stop_the_page(real, saved):
    (saved / "saved.db").write_text("this is not a database, it is a text file")
    at = start("Stock", "Real prices")
    assert "was not saved" in texts(at)
    assert "What the models say" in texts(at)


def test_valuation_shows_where_figures_come_from(real, monkeypatch):
    held = synthetic.make_accounts()
    end = held.years.index[-1]
    table = pd.DataFrame({"Yahoo": [16e6], "SEC": [12e6], "gap": [-0.25]}, ["operating_profit"])
    checked = sec_accounts.CheckedAccounts(
        replace(held, from_sec=frozenset({(end, "interest")})), end, table
    )
    monkeypatch.setattr(sec_accounts, "fetch_checked_accounts", lambda ticker, cik: checked)
    at = start("Valuation", "Real prices")
    figures, differences = at.table[0].value, at.table[1].value
    assert figures.loc["Interest", "Source"] == "SEC"
    assert figures.loc["Sales", "Source"] == "Yahoo"
    assert differences.loc["Operating profit"].tolist() == ["$16.0M", "$12.0M", "-25.0%"]


def test_a_restart_reads_the_saved_analysis(real, monkeypatch):
    before = ok(start("Stock", "Real prices"))
    assert loading.ANALYSIS_FILE.exists()
    st.cache_data.clear()

    def refuse(*args, **kwargs):
        raise AssertionError("the analysis was repeated")

    monkeypatch.setattr(recommend, "analyse", refuse)
    after = ok(start("Stock", "Real prices"))
    assert [m.value for m in after.metric] == [m.value for m in before.metric]


def test_simulated_prices_are_never_saved():
    ok(start("Market"))
    assert not loading.ANALYSIS_FILE.exists()


def test_the_menu_is_there_even_if_loading_fails(fresh, monkeypatch):
    def fail(*args):
        raise ValueError("no prices")

    monkeypatch.setattr(loading, "read_dataset", fail)
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert "no prices" in at.error[0].value
    assert len(next(w for w in at.segmented_control if w.key == "page").options) == 11
