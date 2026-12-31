"""Every table of the app's database. One file holds the models and the stocks they ranked."""

# Raise this when a table changes. An older file is refused, never altered.
VERSION = 1
# What the models learned from, how they tested and what they say. Written by modelling_tables.py.
MODELLING = """
CREATE TABLE IF NOT EXISTS model_runs (
    model_run_id INTEGER PRIMARY KEY,
    saved_at TEXT NOT NULL,           -- UTC
    asof TEXT NOT NULL,               -- last price date
    first_price_date TEXT NOT NULL,
    n_stocks INTEGER NOT NULL, n_prices INTEGER NOT NULL, n_filings INTEGER NOT NULL,
    settings TEXT NOT NULL,           -- JSON of config.Config
    libraries TEXT NOT NULL,          -- JSON of package versions
    code_version TEXT NOT NULL,       -- hash of the stockrec source
    has_details INTEGER NOT NULL,     -- 1 for the run the large tables describe
    fingerprint TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS model_tests (
    model_run_id INTEGER NOT NULL REFERENCES model_runs,
    model TEXT NOT NULL,              -- 'jump' (5% day), 'risk' (volatility) or 'return'
    era TEXT NOT NULL,                -- 'history' decides; 'ai' is only a caution
    n_dates INTEGER NOT NULL, first_date TEXT, last_date TEXT,
    n_rows INTEGER NOT NULL,
    base_rate REAL,                   -- how often it happens to any stock
    met_every_check INTEGER NOT NULL,
    used_in_app INTEGER NOT NULL,
    PRIMARY KEY (model_run_id, model, era)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS test_checks (
    model_run_id INTEGER NOT NULL, model TEXT NOT NULL, era TEXT NOT NULL,
    check_name TEXT NOT NULL, passed INTEGER NOT NULL,
    PRIMARY KEY (model_run_id, model, era, check_name),
    FOREIGN KEY (model_run_id, model, era) REFERENCES model_tests
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS test_metrics (      -- the model and the simple rules it must beat
    model_run_id INTEGER NOT NULL, model TEXT NOT NULL, era TEXT NOT NULL,
    scorer TEXT NOT NULL, metric TEXT NOT NULL, value REAL,
    PRIMARY KEY (model_run_id, model, era, scorer, metric),
    FOREIGN KEY (model_run_id, model, era) REFERENCES model_tests
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS today_scores (      -- includes models the app does not use
    model_run_id INTEGER NOT NULL REFERENCES model_runs,
    model TEXT NOT NULL, ticker TEXT NOT NULL, probability REAL NOT NULL,
    PRIMARY KEY (model_run_id, model, ticker)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS shap_values (
    model_run_id INTEGER NOT NULL REFERENCES model_runs,
    model TEXT NOT NULL, ticker TEXT NOT NULL, input TEXT NOT NULL,
    input_rank REAL,                  -- what the model saw: rank that day, -0.5 to 0.5
    effect REAL,                      -- log-odds
    PRIMARY KEY (model_run_id, model, ticker, input)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS model_inputs (      -- each training and test date; raw values
    date TEXT NOT NULL, ticker TEXT NOT NULL,
    ret_5 REAL, ret_21 REAL, ret_63 REAL, mom_12_1 REAL, vol_21 REAL, vol_63 REAL,
    dist_sma_200 REAL, drawdown_252 REAL, rsi_14 REAL, volume_trend REAL, beta_126 REAL,
    dollar_vol_21 REAL, vol_252 REAL, range_21 REAL,
    max5 REAL, esize REAL, due5 REAL, due5size REAL, since REAL,
    excess_ret REAL, beat REAL, high_vol REAL, dropped REAL, jump REAL,   -- outcomes
    PRIMARY KEY (date, ticker)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS training_dates (    -- the dates that train today's models
    model TEXT NOT NULL, date TEXT NOT NULL,
    PRIMARY KEY (model, date)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS predictions (       -- made without having seen the outcome
    model TEXT NOT NULL, era TEXT NOT NULL, date TEXT NOT NULL, ticker TEXT NOT NULL,
    probability REAL NOT NULL, happened INTEGER NOT NULL,
    PRIMARY KEY (model, date, ticker)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS results_by_date (
    model TEXT NOT NULL, era TEXT NOT NULL, date TEXT NOT NULL,
    measure TEXT NOT NULL, value REAL,
    PRIMARY KEY (model, date, measure)
) WITHOUT ROWID;
"""
# Each day's ranked stocks, and what the viewer filtered and picked. Written by
# screening_tables.py.
SCREENING = """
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
    model_run_id INTEGER REFERENCES model_runs,   -- the models behind it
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
SCHEMA = MODELLING + SCREENING
