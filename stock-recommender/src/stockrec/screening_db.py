"""The screening database: each day's ranked stocks, and what the viewer filtered and picked."""

import json
from pathlib import Path

import pandas as pd

from stockrec import database
from stockrec.config import Config

VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS screen_runs (
    run_id INTEGER PRIMARY KEY,
    saved_at TEXT NOT NULL,           -- UTC
    asof TEXT NOT NULL,               -- last price date
    benchmark TEXT NOT NULL,
    watchlist TEXT NOT NULL,          -- JSON list; it affects final_score and rank
    ranked_by TEXT NOT NULL,          -- 'screen' or 'model'
    risk_flags_from TEXT NOT NULL,    -- 'model' or 'simple rule'
    jump_flags_from TEXT,             -- the same; NULL without earnings dates
    settings TEXT NOT NULL,           -- JSON of config.Config
    model_run TEXT,                   -- model_runs.fingerprint in modelling.db
    fingerprint TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS screened_stocks (
    run_id INTEGER NOT NULL REFERENCES screen_runs,
    ticker TEXT NOT NULL,
    rank INTEGER, passed INTEGER NOT NULL,
    pass_history INTEGER, pass_liquidity INTEGER, pass_volatility INTEGER, pass_drawdown INTEGER,
    screen_score REAL, signal REAL, interest REAL, similar_to TEXT, final_score REAL,
    in_watchlist INTEGER NOT NULL, ai_group INTEGER NOT NULL, frothy INTEGER NOT NULL,
    prob_beat REAL, risk_prob REAL, risk_flag INTEGER, jump_prob REAL, jump_flag INTEGER,
    close REAL,
    ret_5 REAL, ret_21 REAL, ret_63 REAL, mom_12_1 REAL,
    vol_21 REAL, vol_63 REAL, vol_252 REAL, range_21 REAL,
    dist_sma_200 REAL, drawdown_252 REAL, rsi_14 REAL,
    volume_trend REAL, beta_126 REAL, dollar_vol_21 REAL,
    reasons TEXT,
    PRIMARY KEY (run_id, ticker)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS prices (   -- from the first saved asof on; adjusted, so restated
    date TEXT NOT NULL, ticker TEXT NOT NULL,
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (ticker, date)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS filters (  -- each set of Screener filters that hid some names
    filter_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES screen_runs,
    saved_at TEXT NOT NULL,
    settings TEXT NOT NULL,           -- JSON
    n_matching INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS filter_matches (
    filter_id INTEGER NOT NULL REFERENCES filters,
    ticker TEXT NOT NULL,
    PRIMARY KEY (filter_id, ticker)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS comparisons (
    comparison_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES screen_runs,
    saved_at TEXT NOT NULL,
    first_date TEXT NOT NULL, last_date TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS compared_stocks (   -- the benchmark has a row too
    comparison_id INTEGER NOT NULL REFERENCES comparisons,
    ticker TEXT NOT NULL,
    total_return REAL, worst_fall REAL,
    PRIMARY KEY (comparison_id, ticker)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS compared_pairs (    -- also the watchlist and similar names
    comparison_id INTEGER NOT NULL REFERENCES comparisons,
    ticker_a TEXT NOT NULL, ticker_b TEXT NOT NULL,   -- in alphabetical order
    correlation REAL,                 -- 6 months of returns above the benchmark
    PRIMARY KEY (comparison_id, ticker_a, ticker_b)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS selections (
    selection_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES screen_runs,
    saved_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    how TEXT NOT NULL                 -- 'stock page' or 'screener chart'
);
CREATE VIEW IF NOT EXISTS latest_ranking AS
    SELECT r.asof, s.* FROM screened_stocks s JOIN screen_runs r USING (run_id)
    WHERE run_id = (SELECT MAX(run_id) FROM screen_runs)
    ORDER BY s.rank IS NULL, s.rank;
-- A ranking is known after the close, so returns start at the next close.
CREATE VIEW IF NOT EXISTS performance_since AS
    WITH windows AS (
        SELECT run_id, asof, benchmark,
            (SELECT MIN(date) FROM prices WHERE ticker = benchmark AND date > asof) AS bought,
            (SELECT MAX(date) FROM prices WHERE ticker = benchmark) AS until
        FROM screen_runs
    )
    SELECT w.run_id, w.asof, w.bought, w.until, s.ticker, s.rank, s.passed,
        b.close / a.close - 1 AS stock_return,
        y.close / x.close - 1 AS benchmark_return,
        b.close / a.close - y.close / x.close AS excess_return
    FROM windows w
    JOIN screened_stocks s USING (run_id)
    JOIN prices a ON a.ticker = s.ticker AND a.date = w.bought
    JOIN prices b ON b.ticker = s.ticker AND b.date = w.until
    JOIN prices x ON x.ticker = w.benchmark AND x.date = w.bought
    JOIN prices y ON y.ticker = w.benchmark AND y.date = w.until
    WHERE w.until > w.bought;
"""
RANKING_COLUMNS = [
    "rank",
    "passed",
    "signal",
    "interest",
    "similar_to",
    "final_score",
    "in_watchlist",
    "prob_beat",
    "risk_prob",
    "risk_flag",
    "jump_prob",
    "jump_flag",
    "reasons",
]


def save_screen(
    path: str | Path,
    analysis,
    ranking: pd.DataFrame,
    prices: pd.DataFrame,
    watchlist: list[str],
    ai_group: list[str],
    frothy_above: float,
    cfg: Config,
    model_run: str | None = None,
) -> int:
    """Save one day's ranked stocks and return the run id. An identical run is not repeated.

    `analysis` is a recommend.Analysis and `ranking` the table that recommend.recommend made
    from it. `model_run` is the fingerprint of the run in modelling.db behind it.
    """
    stocks = _stock_rows(analysis, ranking, prices, ai_group, frothy_above)
    settings = database.settings_text(cfg)
    # Rounded, because prices downloaded again can differ in the last digits.
    content = stocks.to_csv(float_format="%.6g")
    mark = database.fingerprint(str(analysis.asof), json.dumps(watchlist), settings, content)
    with database.connect(path, SCHEMA, VERSION) as conn:
        known = conn.execute("SELECT run_id FROM screen_runs WHERE fingerprint = ?", (mark,))
        if row := known.fetchone():
            return row[0]
        run = {
            "saved_at": database.now(),
            "asof": f"{analysis.asof:%Y-%m-%d}",
            "benchmark": cfg.benchmark,
            "watchlist": json.dumps(watchlist),
            "ranked_by": "screen" if analysis.prob is None else "model",
            "risk_flags_from": _flags_from(analysis.risk),
            "jump_flags_from": None if analysis.jump is None else _flags_from(analysis.jump),
            "settings": settings,
            "model_run": model_run,
            "fingerprint": mark,
        }
        run_id = database.insert_one(conn, "screen_runs", run)
        rows = stocks.rename_axis("ticker").reset_index()
        rows.insert(0, "run_id", run_id)
        database.insert(conn, "screened_stocks", rows)
        first = conn.execute("SELECT MIN(asof) FROM screen_runs").fetchone()[0]
        recent = prices[prices.index.get_level_values("date") >= first].reset_index()
        database.insert(conn, "prices", recent, replace=True)
    return run_id


def _flags_from(report) -> str:
    return "model" if report.reliable else "simple rule"


def _stock_rows(analysis, ranking, prices, ai_group, frothy_above: float) -> pd.DataFrame:
    """One row per ticker with the columns of `screened_stocks`, in ticker order."""
    out = ranking.reindex(columns=RANKING_COLUMNS)  # no jump columns without earnings dates
    checks = analysis.screen.drop(columns="passed")
    out = out.join(checks).join(analysis.features).sort_index()
    out["close"] = prices["close"].groupby(level="ticker").last()
    out["ai_group"] = out.index.isin(ai_group)
    out["frothy"] = out["dist_sma_200"] >= frothy_above
    return out


def save_filter(path: str | Path, run_id: int, settings: dict, tickers: list[str]) -> None:
    """Save the Screener filters in use and the names that passed them."""
    with database.connect(path, SCHEMA, VERSION) as conn:
        row = {
            "run_id": run_id,
            "saved_at": database.now(),
            "settings": json.dumps(settings),
            "n_matching": len(tickers),
        }
        filter_id = database.insert_one(conn, "filters", row)
        matches = pd.DataFrame({"filter_id": filter_id, "ticker": tickers})
        database.insert(conn, "filter_matches", matches)


def save_comparison(
    path: str | Path, run_id: int, close: pd.DataFrame, falls: pd.DataFrame, corr: pd.DataFrame
) -> None:
    """Save a comparison. `close` and `falls` are dates x tickers; `corr` is ticker x ticker."""
    with database.connect(path, SCHEMA, VERSION) as conn:
        row = {
            "run_id": run_id,
            "saved_at": database.now(),
            "first_date": f"{close.index[0]:%Y-%m-%d}",
            "last_date": f"{close.index[-1]:%Y-%m-%d}",
        }
        comparison_id = database.insert_one(conn, "comparisons", row)
        stocks = pd.DataFrame(
            {"total_return": close.iloc[-1] / close.iloc[0] - 1, "worst_fall": falls.min()}
        )
        stocks = stocks.rename_axis("ticker").reset_index()
        stocks.insert(0, "comparison_id", comparison_id)
        database.insert(conn, "compared_stocks", stocks)
        names = sorted(corr.index)
        pairs = [
            (comparison_id, first, second, corr.loc[first, second])
            for i, first in enumerate(names)
            for second in names[i + 1 :]
        ]
        columns = ["comparison_id", "ticker_a", "ticker_b", "correlation"]
        database.insert(conn, "compared_pairs", pd.DataFrame(pairs, columns=columns))


def save_selection(path: str | Path, run_id: int, tickers: list[str], how: str) -> None:
    """Save the names the viewer opened or picked."""
    rows = pd.DataFrame(
        {"run_id": run_id, "saved_at": database.now(), "ticker": tickers, "how": how}
    )
    with database.connect(path, SCHEMA, VERSION) as conn:
        database.insert(conn, "selections", rows)
