# Contract: schemas and signatures

## File tree

```
bounce-back-trading/
  pyproject.toml  uv.lock  README.md  CLAUDE.md  .gitignore
  universe.txt  watchlist.txt  ai_group.txt   one ticker per line, # comments
  ciks.csv                            ticker,cik for SEC filings
  earnings.csv                        ticker,date of results filings, written by update-earnings
  past_scores/                        scores.parquet and about.json, written by save-scores
  .github/workflows/tests.yml         lint and tests on GitHub
  docs/CONTRACT.md  docs/PLAN.md  docs/JUMP_TEST.md  docs/JUMP_TEST_2027.md
  docs/LONG_HISTORY_TEST.md  docs/ENSEMBLE_PLAN.md
  docs/NEWS_TEST.md  docs/ROADMAP.md
  docs/NIGHT_RULES.md  docs/NIGHT_LOG.md   rules and diary of unattended experiments
  docs/MARKET_VOLATILITY_TEST.md           rules of the one daytime test of experiment 4
  docs/CALM_AND_STORMY.md             rules and result of calm against stormy markets; market_results.csv
  docs/RELEASE_TEST.md                rules and result of experiment 15, FinBERT on earnings releases
  docs/MODEL_SEARCH.md                rules and results of the model search
  docs/QUANT_IDEAS.md                 its rounds six to ten: ideas from published strategies
  docs/STRATEGY_PLAN.md               plan and test rules for three swing strategies, not built
  docs/search_results.csv             every try of the search, written by its commands
  docs/night_results.csv              every result, written by the experiment command
  docs/EQUATIONS.md                   shown by the Equations page; change it with any formula
  app.py                              Streamlit entry point
  app_pages/                          loading and view state, plus one module per page:
    loading.py  view.py  guide.py  market.py  today.py  screener.py  stock.py  headlines.py  compare.py
    valuation.py  models.py  visualizations.py  evidence.py  range_test.py  equations.py
    selected_stock.py                 the one stock selected, and the line that names it on every page
    saving.py                         when and where the app saves real runs
    shap_views.py  ai_era.py          sections shared by pages
    earnings_section.py               the Stock page's moves around earnings
  ui/
    theme.py  colour schemes and the shared chart look
    appearance.py  dark mode and colour scheme controls
    styles.py  components.py  flags.py   page CSS, widgets and warning labels
    charts/   common.py  market.py  price.py  stock.py  models.py  evidence.py  approaches.py
    diagrams.py  Mermaid text for how each modelling approach works
  notebooks/eda.ipynb                 one notebook, outputs stripped
  src/stockrec/
    __init__.py
    config.py
    data.py  price loading and cache
    synthetic.py  fake prices, filing dates and headlines
    demo.py      simulated prices under real tickers, for the online app
    features.py  features and labels
    screen.py
    model.py  ranks, splits, fit
    explain.py  SHAP values and interactions of every model
    evaluate.py  return-model metrics, gate and report text; helpers shared by all gates
    risk.py  volatility-risk gate, report and flags
    earnings.py  SEC filing dates and earnings features
    earnings_moves.py  size of past moves around filings, for display
    jump.py  one-day-move gate, report and flags
    night.py  fair comparison of a new model with the current one, on dates up to 2017
    extra_inputs.py  more inputs for the search, in groups: extra_inputs(history, benchmark)
    quant_inputs.py  inputs after published strategies: quant_inputs(history, benchmark, vix)
    model_search.py  scores many models on 2006 to 2017 and keeps a leaderboard per question
    search_summary.py  summarises both leaderboards for the Visualizations page
    ranges.py      price ranges: inputs, the volatility model and its learned multiples
    range_search.py  compares range models on dates up to 2017, for docs/PRICE_RANGES.md
    market_states.py  the app's models in calm and stormy markets, for docs/CALM_AND_STORMY.md
    teaching.py    one made-up problem with a known answer, learned by every approach
    networks.py    SizeNetwork and OrderNetwork, the search's neural networks (PyTorch)
    night_runs.py  runs an experiment file, refuses what the rules forbid, saves results
    diagnostics.py  ROC, precision-recall and calibration tables from finished tests
    news.py  fetch, score, snapshot
    finbert.py  optional headline tone from a language model
    reasons.py  the reasons text of the recommendations
    past_scores.py  saves and loads the scores of finished tests
    saved_analysis.py  keeps the last real-price analysis in data/, for a quick restart
    recommend.py  interest, ranking, the pipeline
    views.py  look-back calculations for display
    exposure.py  groups that move together, sensitivity to yardsticks
    currency.py  US and Canadian listings in one currency
    sec.py       downloads from data.sec.gov
    accounts.py  accounts from Yahoo, quality measures, the start of a valuation
    sec_accounts.py  accounts from SEC filings, added to Yahoo's and compared with them
    valuation.py  ten-year forecast, value of a share, growth the price implies
    database.py  SQLite helpers for the app's database
    schema.py    every table of the app's database
    screening_tables.py  saves ranked stocks and the viewer's choices
    modelling_tables.py  saves model data, tests and scores
    cli.py
  tests/                              one test file per module; the database modules share one
```
Generated and git-ignored: `data/`, `artifacts/`.

## Conventions
- **Panel**: DataFrame with sorted, unique MultiIndex `(date, ticker)`. `date` is tz-naive midnight, normalised with `.as_unit("ns")`. `ticker` is an uppercase string.
- **Calendar**: the benchmark's sorted dates (`pd.DatetimeIndex`). All day counts are positions in this calendar.
- Data at date *t* means "known after the close of *t*".
- Floats are float64. Missing means NaN, never a sentinel.
- Functions do not mutate inputs. Only `accounts.py`, `data.py`, `earnings.py`, `sec.py`, `sec_accounts.py`, `news.py`, `night_runs.py`, `finbert.py`, `past_scores.py`, `saved_analysis.py`, `database.py`, `screening_tables.py`, `modelling_tables.py`, `cli.py` and the app do I/O. `src/stockrec` calculates; `ui/` only presents (it computes no metrics).
- `source` is `"yfinance"` or `"synthetic"`. All user-facing output for synthetic runs must show `SYNTHETIC DATA`.

## config.py
Models learn from, and are judged on, outcomes known before `ai_era_from`. Later dates are scored separately as a caution. The rules and results are in `docs/LONG_HISTORY_TEST.md`. The price cache has one folder per `start`.
```python
@dataclass(frozen=True)
class Config:
    benchmark: str = "SPY"
    start: str = "1993-01-29"       # first day of SPY
    ai_era_from: str | None = "2022-11-30"  # None: every date counts
    sealed: tuple[str, str] | None = ("2027-01-01", "2027-12-31")  # AI-era dates kept for one test
    sealed_min_dates: int = 45
    horizon: int = 21
    min_train: int = 378
    test_size: int = 63         # must be a multiple of horizon
    embargo: int = 5
    train_step: int = 5
    cost_bps: float = 10.0      # per side
    top_frac: float = 0.2
    min_names: int = 10         # test dates with fewer names are skipped
    min_tstat: float = 2.0
    trust_return_model: bool = False  # whether a return model that passes may rank stocks
    min_test_dates: int = 24
    min_dollar_vol: float = 1e7
    max_vol: float = 0.80
    max_drawdown: float = -0.50
    interest_weight: float = 0.3
    risk_design: tuple[str, str] | None = ("2015-01-01", "2020-12-31")  # never counts for the risk gate
    jump_size: float = 0.05         # one-day move, either way
    jump_horizon: int = 5
    jump_min_tstat: float = 3.0
    news_lookback_days: int = 7
    min_headlines: int = 3

FEATURES: list[str]            # the 11 return-model features, in the order below
FEATURE_NAMES: dict[str, str]  # display wording of each
JUMP_FEATURE_NAMES: dict[str, str]  # the same for JUMP_FEATURES
RISK_FEATURES: list[str] = ["vol_21", "vol_63", "vol_252", "range_21"]
JUMP_FEATURES: list[str] = ["vol_63", "vol_252", "range_21", "max5", "esize", "due5", "due5size", "since"]
```

## Dataframes

**prices** (panel, includes benchmark rows): `open, high, low, close, volume`, all float64, split- and dividend-adjusted.

**features** (panel): full grid of calendar dates x non-benchmark tickers. All columns float64, NaN until the full window exists.

| column | definition at t |
|---|---|
| ret_5, ret_21, ret_63 | close[t]/close[t-n] - 1 |
| mom_12_1 | close[t-21]/close[t-252] - 1 |
| vol_21, vol_63 | std of daily returns x sqrt(252) |
| dist_sma_200 | close/SMA200 - 1 |
| drawdown_252 | close/max(close over 252 days) - 1, always <= 0 |
| rsi_14 | RSI from simple 14-day means of gains and losses, 0 to 100; 50 if both are zero |
| volume_trend | log(mean 5-day dollar volume / mean 63-day dollar volume) |
| beta_126 | cov(stock, benchmark)/var(benchmark) over 126 daily returns |
| dollar_vol_21 | median of close x volume over 21 days (screen only, not in FEATURES) |
| vol_252 | std of 252 daily returns x sqrt(252) (not in FEATURES or `pass_history`) |
| range_21 | sqrt(21-day mean of log(high/low)^2); 0 on forward-filled days (same) |

Gaps: reindex to the calendar, forward-fill close by at most 5 days, and set volume to 0 on filled days. Never back-fill.

**labels** (same index as features): `excess_ret` float64, `beat` float64 (1.0/0.0/NaN), `label_end` datetime64[ns] (calendar[p+1+horizon], NaT if not yet observed), then two float64 1.0/0.0/NaN columns:

| column | definition at t |
|---|---|
| high_vol | per-date pct rank of std(daily returns t+2..t+1+horizon) > 0.8 |
| dropped | min(close[t+2..t+1+horizon])/close[t+1] - 1 <= -0.10. Reported only, never trained on |

**screen** (same index): `pass_history, pass_liquidity, pass_volatility, pass_drawdown, passed` bool; `screen_score` float64 in [0,1], NaN when `pass_history` is False.

**oos** (panel, test dates only): `prob` float64, `fold` int64.

**headlines** (RangeIndex): `ticker` str, `published` datetime64[ns, UTC], `title` str, `publisher` str, `url` str.

**sentiment** (index `ticker`): `sentiment` float64 in [-1,1], NaN if too few headlines; `n_headlines` int64; `sentiment_label` str, one of `positive, neutral, negative, insufficient`.

**recommendations** (index `ticker`, sorted by rank, screened-out names last):

| column | dtype | meaning |
|---|---|---|
| rank | Int64 | 1..n for passed names, NA otherwise |
| in_watchlist, passed | bool | |
| signal | float64 | 0 to 1 percentile among passed names; NaN if not passed |
| signal_source | str | `model` or `screen`, same for all rows |
| prob_beat | float64 | NaN on every row unless signal_source is `model` |
| interest | float64 | 0 to 1 |
| similar_to | str | closest watchlist ticker, or "" |
| final_score | float64 | (1-w)*signal + w*interest; w = 0 if watchlist is empty |
| sentiment, n_headlines, sentiment_label | as above | display only; real runs use news up to now, synthetic runs up to the last price date |
| risk_prob | float64 | model probability of `high_vol`; NaN if the risk gate fails or features are incomplete |
| risk_flag | boolean | top 20% on the date among all names with complete RISK_FEATURES; NA if not scored |
| jump_prob, jump_flag | float64, boolean | only with earnings data; NaN probability if the jump gate fails |
| reasons | str | joined with "; " |

Column order is as listed. Risk and jump warnings never change `rank`, `signal` or `final_score`.

## Public functions
```python
# data.py
def read_tickers(path: str | Path) -> list[str]
def read_cached_prices(tickers, cfg, cache_dir="data/cache") -> pd.DataFrame  # never downloads; ValueError if a file is missing
def load_prices(tickers: list[str], cfg: Config, cache_dir: str | Path = "data/cache",
                max_age_hours: float = 12) -> pd.DataFrame

# synthetic.py   (benchmark "SYN_MKT", stocks "SYN_001", "SYN_002", ...)
CONFIG: Config   # no AI era, no sealed test, no design dates, return model trusted
def make_prices(mode: Literal["noise", "signal", "risk", "jump"], n_tickers: int = 40,
                n_days: int = 1500, seed: int = 0) -> pd.DataFrame
def make_earnings(prices: pd.DataFrame, seed: int = 0) -> pd.DataFrame
def make_headlines(tickers: list[str], asof: pd.Timestamp, seed: int = 0) -> pd.DataFrame
def bars(rng, dates, ticker, returns, base_volume) -> pd.DataFrame   # these three also serve demo.py
def ar1(shocks: np.ndarray, phi: float) -> np.ndarray
def report_days(n_tickers: int, n_days: int, seed: int) -> list[np.ndarray]

# demo.py   (real tickers, simulated prices, no market data)
CONFIG: Config   # synthetic.CONFIG with the real benchmark ticker
STOCKS: dict[str, Stock]; STARTING_WATCHLIST: list[str]
LINKED: dict[str, tuple[dict[str, float], float]]       # {yardstick: planted link}, price
def make_prices(seed=SEED) -> pd.DataFrame
def make_earnings(seed=SEED) -> pd.DataFrame
def make_extra_prices(prices, seed=SEED) -> pd.DataFrame   # other yardsticks and LINKED names

# features.py   (all look-ahead lives in make_labels and make_jump_labels)
def get_calendar(prices: pd.DataFrame, benchmark: str) -> pd.DatetimeIndex
def wide_close(prices: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame  # gaps stay NaN; tickers in order
def compute_features(prices: pd.DataFrame, benchmark: str) -> pd.DataFrame
def make_labels(prices: pd.DataFrame, benchmark: str, horizon: int) -> pd.DataFrame
def make_jump_labels(prices, benchmark, horizon, size) -> pd.DataFrame  # column jump: 1.0/0.0/NaN

# screen.py
def apply_screen(features: pd.DataFrame, cfg: Config) -> pd.DataFrame

# model.py
class Fold(NamedTuple):
    train_dates: pd.DatetimeIndex
    test_dates: pd.DatetimeIndex
def rank_features(features: pd.DataFrame, columns: list[str] = FEATURES) -> pd.DataFrame
def last_train_position(test_start: int, horizon: int, cfg: Config) -> int
def ai_era_start(calendar, cfg) -> int                 # position; len(calendar) if there is none
def test_blocks(calendar, first, horizon, cfg)         # (start, end, last train position) of each block
def final_train_dates(calendar, horizon, cfg) -> pd.DatetimeIndex   # what trains today's model
def training_rows(features, calendar, cfg, columns=FEATURES, horizon=None) -> pd.DataFrame  # ranked
def walk_forward_splits(calendar: pd.DatetimeIndex, cfg: Config) -> list[Fold]
def build_model(name: Literal["logit", "hgb"] = "logit") -> Pipeline
def predict_oos(features, labels, calendar, cfg, model_name="logit",
                columns=FEATURES, target="beat", saved=None) -> pd.DataFrame
    # saved: rows of an earlier call (oos schema); their folds are kept, not refitted
def rows_on(table, dates) -> pd.DataFrame | pd.Series   # the rows of a (date, ticker) table on dates
def fit_final(features, labels, calendar, cfg, columns=FEATURES, target="beat") -> Pipeline  # logit

# explain.py   (log-odds; a row's values plus the baseline give its score)
class Explained(NamedTuple): values, inputs                  # rows x inputs; SHAP values and ranks
class Explanation(NamedTuple): baseline, today, past, interactions
    # today: Explained, index ticker; past: up to SAMPLE training rows, index (date, ticker)
    # interactions: input x input, average size of each joint effect; all zero for a linear model
def linear_values(model, X) -> pd.DataFrame                  # ValueError unless a logit
def explainable(model, today, training_rows) -> Explainable  # model, today, past: nothing is calculated yet
def explain(item: Explainable) -> Explanation  # takes seconds for trees
def related_inputs(explanation, min_share=0.1, most=4) -> list[tuple[str, str]]  # strongest first

# evaluate.py
@dataclass(frozen=True)
class EvalReport:
    model_name: str
    n_test_dates: int
    summary: pd.DataFrame   # index: model, momentum, screen
                            # cols: mean_ic, ic_tstat, auc, top_excess, top_excess_net
    by_date: pd.DataFrame   # index: date; cols: ic_model, ic_momentum, ic_screen,
                            # net_model, n_names
    brier: float
    brier_base: float
    checks: dict[str, bool] # enough_dates, ic_significant, beats_baselines, positive_net
    scored: pd.DataFrame    # evaluated rows (date, ticker): model, momentum, screen, beat
    @property
    def has_edge(self) -> bool   # all(checks.values())
def evaluate(oos, labels, features, screen, cfg, model_name="logit") -> EvalReport
def format_report(report: EvalReport, cfg: Config, source: str,
                  n_trials: int | None = None) -> str               # markdown
# shared with the risk and jump gates
def in_ai_era(table, cfg) -> np.ndarray                 # True for rows that only serve as a caution
def tstat(values: pd.Series) -> float                    # NaN with no spread
def flag_top(scores: pd.Series, cfg: Config) -> pd.Series  # per-date top_frac; flat date: nobody
def auc_by_date(data, target: str, scorers: list[str]) -> pd.DataFrame
    # index date; cols n_names, auc_<scorer>; one-class dates skipped
def report_header(source: str, verdict: str) -> list[str]
def check_lines(checks: dict[str, bool], details: dict[str, str]) -> list[str]

# risk.py
@dataclass(frozen=True)
class RiskReport:
    n_test_dates: int
    summary: pd.DataFrame   # index: model, vol_63, vol_252
                            # cols: auc, gain_tstat, hit_rate, drop_flagged, drop_rest
    by_date: pd.DataFrame   # index: date; cols: n_names, auc_model, auc_vol_63, auc_vol_252
    chance: float           # mean high_vol on evaluated rows
    checks: dict[str, bool] # enough_dates, beats_vol_63, beats_vol_252, drops_more
    by_fifth: pd.DataFrame  # index fifth 1..5; cols n (stock-dates), high_vol, dropped
                            # (per-date means, averaged), for the scorer in use
    scored: pd.DataFrame    # evaluated rows: model, vol_63, vol_252, high_vol, dropped
    reliable: bool          # property: all(checks.values())
    scorer: str             # property: "model" if reliable else "vol_63"
def predict_risk(features, labels, calendar, cfg, saved=None) -> pd.DataFrame   # oos schema
def gate_rows(oos, cfg) -> pd.DataFrame       # before the AI era and outside risk_design
def evaluate_risk(oos, labels, features, cfg) -> RiskReport
def format_risk(report, cfg, source, n_trials=None) -> str          # markdown
def current_risk(features, calendar, cfg, model) -> pd.DataFrame   # model None: 3-month volatility
    # last date; index ticker; cols risk_prob, risk_flag, risk_fifth (Int64, NA if not scored)
    # fifth = ceil(per-date pct rank x 5 - 1e-9), from the score used for the flags

# sec.py
def get_json(path) -> dict                                 # data.sec.gov; <= 8 requests a second, 4 attempts, none after a 404
def read_ciks(path="ciks.csv") -> dict[str, int]

# earnings.py
def read_earnings(path="earnings.csv") -> pd.DataFrame      # ticker, date; empty if missing; ValueError if malformed
def update_earnings(tickers, ciks_path="ciks.csv", path="earnings.csv") -> pd.DataFrame
def earnings_features(prices, earnings, benchmark, horizon) -> pd.DataFrame  # (date, ticker): due5, esize, since
def upcoming(earnings, calendar, days=14) -> pd.DataFrame        # ticker, date, estimated (always True)

# earnings_moves.py   (display only)
class MoveSummary(NamedTuple): reports, typical, typical_other, beat, beat_other
def two_day_moves(close, filings) -> pd.DataFrame
    # by date, from the close before to the close after; cols size, usual, beat, report, near
    # usual = 1.2816 x sqrt(2) x std of the 63 daily changes up to the close before
def summary(moves) -> MoveSummary                                # medians and shares; "other" excludes `near`

# jump.py
@dataclass(frozen=True)
class JumpReport:
    n_test_dates: int
    summary: pd.DataFrame   # index: model, vol_63, hand2, hand3, hand_max
                            # cols: auc, gain, gain_tstat, hit_rate (top fifth), rest_rate
    by_date: pd.DataFrame   # index: date; cols: n_names, auc_<scorer> for each scorer
    chance: float
    checks: dict[str, bool] # enough_dates, beats_vol_63, beats_hand2, beats_hand3, beats_hand_max
    scored: pd.DataFrame    # evaluated rows: one column per scorer, and jump
    reliable: bool          # property: all checks
    scorer: str             # property: "model" if reliable else "hand2"
def jump_features(prices, earnings, cfg) -> pd.DataFrame
def predict_jump(features, labels, calendar, cfg, saved=None) -> pd.DataFrame  # oos schema
def evaluate_jump(oos, labels, features, cfg) -> JumpReport
def fit_today(features, labels, calendar, cfg) -> HistGradientBoostingClassifier
def current_jump(features, calendar, cfg, model) -> pd.DataFrame           # ticker; jump_prob, jump_flag
    # model None: flags from hand2, jump_prob NaN
def format_jump(report, cfg, source, n_trials=None) -> str

# diagnostics.py   (describe a finished test; never used to choose or tune a model)
def threshold_sweep(scored, target, scorers) -> pd.DataFrame
    # index (scorer, share flagged per date); cols precision, recall, false_alarms
def calibration(prob, outcome) -> pd.DataFrame     # index bin 0..9; cols predicted, observed, n (>= 30)
def calibration_bin(prob) -> pd.Series
def said_and_happened(prob, outcome, groups) -> pd.DataFrame  # index group; cols n (>= 30), predicted, observed

# news.py
def fetch_headlines(tickers: list[str], limit: int = 10) -> pd.DataFrame
def score_headlines(headlines: pd.DataFrame) -> pd.DataFrame        # adds `score`
def read_snapshot(path) -> pd.DataFrame                             # with fetched_at, UTC
def summarise_sentiment(headlines: pd.DataFrame, asof: pd.Timestamp, cfg: Config) -> pd.DataFrame
def log_collection(path, fetched, new) -> None                      # one row per full run
def read_collections(path) -> pd.DatetimeIndex                      # UTC
def missed_collections(collected, now) -> list[pd.Timestamp]        # a day runs 18:00 to 18:00, New York
def collection_due(collected, now) -> bool
def save_snapshot(headlines: pd.DataFrame, path: str | Path = "data/headlines.csv") -> int

# finbert.py   (optional packages and model; never downloads; display only)
def is_installed() -> bool
def score_titles(titles: list[str]) -> pd.DataFrame     # positive, negative, neutral, tone = positive - negative

# reasons.py
def write_reasons(table, features_now, screen_now, cfg, contributions=None) -> pd.Series

# saved_analysis.py   (a pickle: written and read only in data/, never shared)
def key_for(prices, earnings, past, cfg) -> str  # changes with data, settings, code and libraries
def save(path, key, analysis) -> None
def load(path, key) -> Analysis | None  # None unless the key matches

# past_scores.py   (scores only: no prices and no outcomes)
class PastScores(NamedTuple): saved_on, tables   # tables: "report", "risk", "jump", oos schema
def save(folder: Path, tables, tickers) -> None
def load(folder: Path, tickers) -> PastScores | None   # None if the scoring code or tickers changed

# recommend.py
@dataclass(frozen=True)
class RunResult: source, asof, report, recommendations, risk, jump=None
@dataclass(frozen=True)
class Analysis: source, asof, report, risk, features, screen, today_risk, prob, contributions, jump=None, today_jump=None,
    explainable={}, ai_era={}, ai_era_froth=None
    # both dicts are keyed "report", "risk", "jump"; a failed model is still explained
    # ai_era: the same reports on AI-era dates; ai_era_froth: dist_sma_200 of its jump rows
def interest_scores(prices, watchlist: list[str], benchmark: str, window: int = 126) -> pd.DataFrame
def rank_candidates(features_now, screen_now, interest, cfg, prob=None, contributions=None,
                    sentiment=None, risk=None, jump=None) -> pd.DataFrame
def score_past(prices, cfg, earnings) -> dict[str, pd.DataFrame]  # every score before the AI era
def analyse(prices, cfg, source, earnings=None, past=None) -> Analysis  # everything slow
    # past: PastScores; outcomes, metrics and verdicts still come from prices
def recommend(analysis, prices, watchlist, cfg, headlines=None) -> pd.DataFrame
def run_pipeline(prices, watchlist, cfg, source, headlines=None, earnings=None) -> RunResult

# valuation.py   (arithmetic on stated assumptions; untested; never ranks a stock)
class Company: sales, margin, tax_rate, depreciation, shares, dividend, cash, debt, interest, other_claims
class Drivers: growth_early, growth_late, growth_forever, margin, return_on_new, cost_of_equity,
    dividend_growth, exit_multiple
    # .problem -> str | None: why no value can be given
class Value(NamedTuple): total, first_years, later_years, cash_and_claims     # per share; NaN if .problem
class Refinanced(NamedTuple): interest, coverage, cash_change
def forecast(company, drivers) -> pd.DataFrame       # index year 1-10; sales ... owner_cash, dividend
def share_value(company, drivers) -> Value
def exit_price(company, drivers) -> float
def shareholder_return(company, drivers, price) -> float
def value_by_growth(company, drivers) -> pd.Series   # index: steady growth, years 1-10
def implied_growth(company, drivers, price) -> list[float]   # none, one or several answers
def scenarios(base) -> dict[str, Drivers]            # Bear, Base, Bull
def sensitivity(company, drivers, costs, growths) -> pd.DataFrame
def refinance(debt, rate, profit, tax_rate, amount, new_rate) -> Refinanced

# accounts.py
class Accounts: name, sector, industry, currency, shares
    years: pd.DataFrame                              # ROWS by fiscal year end
    recent: pd.DataFrame                             # the latest four quarters, same columns
    from_sec: frozenset[(period end, column)]        # figures taken from SEC filings
    # .latest -> pd.Series: the newest 12 months;  .source(column) -> "Yahoo" | "SEC"
def fetch_accounts(ticker) -> Accounts               # Yahoo, with gaps; ValueError without accounts
def complete(held) -> Accounts                       # drops periods the forecast cannot start from
def only_leases(years) -> bool                       # debt is known and was never borrowed money
def quality(years) -> pd.DataFrame                   # cash, returns and debt measures by year
def quality_by_period(accounts) -> pd.DataFrame      # the same, then the latest four quarters
def starting_point(accounts) -> tuple[Company, list[str]]    # and notes; ValueError says why not
def past_growth(years) -> float
def default_drivers(company, years, price) -> Drivers

# sec_accounts.py   (Yahoo first; a filing's label must be within 10% of Yahoo in the latest shared year)
class Filings: amounts, year_ends                    # {label: {(start or None, end): dollars}}
    # .period_ends;  .balance(label, end);  .flow(label, end): the 12 months to `end`
def parse_filings(company_facts) -> Filings
def fetch_filings(cik) -> Filings
class Choice(NamedTuple): labels, in_use            # in_use: those reported in the year compared
def trusted_labels(filings, years) -> dict[str, list[Choice]]
def add_filings(held, filings) -> Accounts           # fills blanks, adds newer periods
def differences(held, filings) -> (year | None, pd.DataFrame)    # over 2%; cols Yahoo, SEC, gap
class CheckedAccounts: accounts, compared, differences
def fetch_checked_accounts(ticker, cik) -> CheckedAccounts       # Yahoo alone if the SEC fails

# views.py   (`close` is wide dates x tickers including the benchmark; nothing looks ahead or back-fills)
FINGERPRINT: list[str]                                   # features shown per stock
class MarketSummary(NamedTuple): rising, median_return, benchmark_return, frothy_share
def close_table(prices, benchmark) -> pd.DataFrame                  # benchmark calendar, ffill <= MAX_FILL
def close_on(prices, calendar) -> pd.DataFrame                       # the same, on another calendar
def daily_moves(close, days=63) -> pd.DataFrame                     # last, change, usual, times_usual, from_high, mark
def recent_volatility(close, days=63) -> pd.Series                  # annualised
def window_returns(close, days) -> pd.Series                        # all NaN if history is too short
def market_summary(returns, benchmark, distance_from_average, frothy_above) -> MarketSummary
def percentile_fingerprint(features_now, ticker) -> pd.Series       # 0 to 100, index FINGERPRINT
def probability_steps(baseline, contributions) -> pd.DataFrame      # cols before, after; probability
def group_index(close, group, benchmark) -> pd.DataFrame            # "AI group", "Rest", benchmark; 100 on row 0
def drawdown(close)                                                 # close / running max - 1
def weekly_bars(bars) -> pd.DataFrame                               # indexed by each week's last real date
def spread_cone(close, steps=21, window=63) -> pd.DataFrame         # cols lo80, lo50, mid, hi50, hi80
def cone_coverage(close, steps=21, window=63) -> tuple[int, int]    # (inside, total), non-overlapping
def closest(close, ticker, benchmark, n=8, window=126) -> pd.Series
def cluster_corr(close, tickers, benchmark, window=126) -> pd.DataFrame

# exposure.py   (display only; two years of 5-day moves)
YARDSTICKS: dict[str, str]                                          # ticker by name
def weekly_returns(close) -> pd.DataFrame                           # 5-row blocks that do not overlap
def overlapping_returns(close) -> pd.DataFrame                      # a 5-day return for every day
def with_enough_history(returns) -> pd.DataFrame                    # 52 weeks or more
def group_names(returns, same_bet=0.5) -> pd.DataFrame              # group (1 = largest), link
def separate_bets(returns) -> float
def yardstick_returns(returns, yardsticks) -> pd.DataFrame          # technology is beyond the market
def sensitivities(returns, yardsticks) -> pd.DataFrame
    # ticker, yardstick, per_point, low, high, clear, usual_week, explained

# currency.py   (display only)
def listed_in(ticker) -> str | None                                 # "CAD", "USD" or None if unknown
def in_canadian_dollars(close, rate) -> pd.DataFrame                # drops names of unknown currency
def last_in_us_dollars(prices, rate) -> float                       # ValueError if it cannot be converted

# database.py
def connect(path, tables=schema.SCHEMA, version=schema.VERSION)   # context manager: one transaction; ValueError on another table layout
def insert(conn, table, rows, replace=False) -> None
def insert_one(conn, table, row: dict) -> int                      # the new row's id
def frame_hash(frame) -> str        # also: now, settings_text, code_version, fingerprint

# screening_tables.py   (tables: see schema.py)
def save_screen(path, analysis, ranking, prices, watchlist, ai_group, frothy_above, cfg, model_run_id=None) -> int   # run id
def save_filter(path, run_id, settings: dict, tickers) -> None
def save_comparison(path, run_id, close, falls, corr) -> None
def save_selection(path, run_id, tickers, how) -> None

# modelling_tables.py   (tables: see schema.py)
def save_run(path, analysis, prices, earnings, cfg) -> int         # model_run_id

# cli.py
def main(argv: list[str] | None = None) -> int
```
`interest_scores` returns index `ticker`, columns `interest, similar_to`. `features_now` and `screen_now` are the last-date slices indexed by `ticker`. In `Analysis`, `features` and `screen` are those slices; `prob` and `contributions` are None unless the return model passes and `trust_return_model` is True. Without earnings (None or empty) `jump` and `today_jump` are None and the table has no jump columns. Warning reasons say " (simple rule)" (or name recent volatility) when the model failed its gate.

## Split arithmetic
A test block starts at position `s` (first `s = min_train`, then `+= test_size`). Test positions are `s, s+horizon, ...` within the block, keeping only `p + 1 + horizon <= len(calendar) - 1`. The last usable train position is `s - embargo - horizon - 2`, so every training label ends more than `embargo` days before `s`. Train positions step by `train_step`.

No test label crosses into the AI era. The AI era is one block, whose model learns only from labels that end before it; that is also today's model.

The AI era's block stops before the first outcome that reaches `Config.sealed`, so no command and no page scores those dates. Only `predict_sealed` does, and it refuses until every outcome is known. See `docs/JUMP_TEST_2027.md`.

## CLI
```
stockrec evaluate  [--target return|risk|jump] [--synthetic noise|signal|risk|jump] [--from DATE]
                   [--era history|ai|sealed] [--to DATE] [--universe F] [--watchlist F] [--model logit|hgb]
stockrec recommend [--synthetic noise|signal|risk|jump] [--universe F] [--watchlist F] [--top 10] [--no-news]
stockrec update-earnings [--universe F]
stockrec snapshot-news [--if-due] [--universe F] [--watchlist F]
stockrec save-scores [--universe F]          # refits every past test; writes past_scores/
stockrec search FILE [--question jump|volatility] [--retrain DAYS] [--jobs N] [--only NAME ...] [--top N] [--cache DIR] [--universe F]
stockrec search-blend NAME MEMBER ... [--question jump|volatility] [--retrain DAYS] [--cache DIR] [--universe F]
stockrec compare-ranges [--jobs N] [--cache DIR] [--universe F]
stockrec compare-markets [--cache DIR] [--universe F]   # needs past_scores/; refits nothing
stockrec experiment FILE --period design|validation [--version V] [--cache DIR] [--universe F]
```
- `jump` uses the hgb model only; the other targets default to logit, and `risk` allows only logit.
- `--to` cuts prices before features and labels are built, so no later price is used anywhere.
- `--from` drops earlier test dates only. Training still starts at the first date.
- `--era ai` scores the AI-era dates instead of those that count, and says it is a caution.
- `--era sealed` is the one final run on the sealed dates. It needs `--target jump`, takes no `--from` or `--to`, and needs `sealed_min_dates` test dates to pass.
- Real runs log to `artifacts/trials.csv`: `time, model, horizon, target, era, from, to`, then `mean_ic, ic_tstat, has_edge` (return) or `auc, gain_tstat` (the smallest), `reliable` (risk, jump). Old rows get target `return`.
- `snapshot-news --if-due` does nothing if headlines were collected since the last 18:00 in New York. Full runs are logged in `data/collections.csv`.
- Real `--target jump` needs `earnings.csv`; `recommend` shows the jump flag only if it exists.

## Model search

Rules and results: `docs/MODEL_SEARCH.md` for 5% days and `docs/VOLATILITY_SEARCH.md` for high volatility. `QUESTIONS` holds one `Question(outcome, horizon, targets, results, scores)` for each, `jump` and `volatility`. A search file defines `CANDIDATES`, a list of `Candidate(name, model, inputs="current", target="jump", train_every=None)`. `train_every` is the number of trading days between training dates; None means `cfg.train_step`. `inputs` is `risk` (the app's volatility model), `current`, `market` or `all`, and may add groups of `extra_inputs.py` and `quant_inputs.py`, as in `all+timing+vix`; `target` is `jump` or `level` for 5% days, and `high_vol`, `size`, `rank` or `level` for volatility. Every model is scored on the question's `outcome`.

```python
def prepare(question, prices, earnings, vix, cfg) -> SearchData  # nothing after LAST_DAY, 2017-12-31
def walk_forward(candidate, data, retrain, cfg) -> pd.Series
def summarise(scores, data, cfg) -> dict  # auc, auc_early, auc_late, top_fifth
def run(candidates, data, retrain, cfg, jobs=1) -> Iterator[dict]
def blend(name, members, data, retrain, cfg) -> dict
def read_results(path) -> pd.DataFrame  # best first
```

- A name is scored once per `retrain`. `docs/search_results.csv` and `docs/volatility_search_results.csv` have `name, retrain, inputs, target, auc, auc_early, auc_late, top_fifth`; for a blend, `inputs` lists its members. Never edit them.
- `vix` is the VIX's daily close. The search commands read it from the price cache, as `^VIX`.
- Each model's scores are kept in `data/search/` or `data/search_volatility/`, which are not committed.

## Price ranges

Rules and results: `docs/PRICE_RANGES.md`. `training_universe.csv` has `ticker, group` (`member` or `former`) for companies beyond `universe.txt`; only this comparison uses them.
```python
def make_range_labels(prices, benchmark, horizon) -> pd.DataFrame  # features.py: move, vol; looks ahead
def range_inputs(prices, vix, earnings, benchmark, horizon, every=1) -> pd.DataFrame  # INPUTS
class RangeModel: volatility, horizon, multiples  # fit(inputs, labels), predict(inputs) -> QUANTILES
def prepare(prices, vix, earnings, own, horizon, cfg) -> RangeData  # nothing after LAST_DAY
def walk_forward(data, cfg, jobs=1) -> pd.DataFrame  # columns (model, quantile)
def compare(prices, earnings, own, groups, cfg, jobs=1) -> pd.DataFrame  # by horizon, group, model
def choose(summaries) -> str
def marks(summary, name) -> dict[str, bool]
def read_results(path=RESULTS) -> pd.DataFrame
```
- `prices` for `compare` include the VIX under `^VIX`. `docs/range_results.csv` is written by the command; never edit it.

## Calm and stormy markets

Rules and result: `docs/CALM_AND_STORMY.md`. `docs/market_results.csv` is written by the command; never edit it.
```python
# market_states.py   (describes finished tests; changes no model or gate)
def market_states(benchmark_close) -> pd.Series          # calm, middle, stormy; only what was known that day
def daily_measures(prices, earnings, saved, cfg) -> dict[str, pd.DataFrame]
    # "jump", "risk": auc, gain, hit_rate, base_rate, state by date; nothing after LAST_DAY, 2017-12-31
def compare(table, measure, block) -> Comparison         # stormy minus calm, 99% range, halves, clear
def averages(tables) -> pd.DataFrame                     # by model and state
def comparisons(tables) -> pd.DataFrame                  # by model and measure
```

## Night experiments

Rules: `docs/NIGHT_RULES.md`. An experiment file defines `NUMBER` (1 to 15) and `VERSIONS` (name -> `Version`, at most three).
```python
# night.py: calculates only
PERIODS, MIN_GAIN, MIN_TSTAT, RESULT_COLUMNS  # rival, auc_new, auc_rival, gain, tstat
class History(NamedTuple): prices, earnings, calendar, features
class Version: fit_predict, ranked=None, raw=(), new_inputs=None, n_fits=1
JUMP, RISK: Question  # target, inputs, rules, min_dates, and how the current model predicts
def make_history(prices, earnings, last_day, cfg) -> History  # cuts first, then calculates
def check_no_lookahead(version, history, cfg) -> None  # ValueError
def score_rivals(version, question, history, since, cfg) -> tuple[pd.DataFrame, list[str]]  # rows, rivals
def compare_rivals(daily, rivals) -> pd.DataFrame  # RESULT_COLUMNS, from auc_by_date
def compare(version, question, history, since, cfg) -> tuple[pd.DataFrame, pd.DatetimeIndex]
def candidate_checks(validation, n_dates, design_gain, question, min_tstat=MIN_TSTAT) -> dict[str, bool]
# night_runs.py: files and refusals
def load_experiment(path) -> tuple[int, dict[str, Version]]
def fingerprint(path) -> str
def read_results(path=RESULTS) -> pd.DataFrame
def versions_to_run(results, number, code, period, names, chosen, repeat=False) -> list[str]
def run(path, period, chosen, prices, earnings, cfg, results_file=RESULTS, repeat=False) -> tuple[pd.DataFrame, dict | None]
```
- `check_no_lookahead` hides later prices after each of `LOOKAHEAD_CUTS` and compares the new inputs.
- `repeat` allows one more design run after the file was fixed, with the same versions and before any validation score. Both runs stay in the results; the latest one counts.
- `candidate_test.py` is the one test in `docs/MARKET_VOLATILITY_TEST.md`: `check_allowed()`, `run(prices, earnings, cfg) -> str`, `yearly_gains`, `hit_rates`, `pass_marks`. `stockrec test-candidate` only checks that it may run; `--run-once` runs it. It refuses once `docs/MARKET_VOLATILITY_RESULT.md` exists, or if the experiment file, the current model, the stock list or the software changed.
- Experiments from 9 on need t of `MIN_TSTAT_ADDED` (3.5) instead of 3.0.
- The rivals are the current model and the simple rules it had to beat, on identical rows. The current model runs through `predict_jump` or `predict_risk`, with rows sorted by date and ticker.
- A version with `n_fits` above 1 also faces the current model averaged over as many shuffled copies.
- `docs/night_results.csv`: `time, experiment, code, period, version, n_dates, first, last`, then `RESULT_COLUMNS`, one row per rival. It is saved before the results are printed.

## Risk classifier

**Design dates do not count.** `risk.gate_rows` drops `Config.risk_design` from the gate, because the features were chosen on 2015 to 2020. Do not shorten it.

**Risk gate (predeclared, logit only)**
- Population: all names with complete RISK_FEATURES, not only screened names.
- Skip dates with fewer than `min_names` names or only one `high_vol` class.
- All metrics are per-date values averaged over dates.
- `gain_tstat` on a baseline row is the paired t of (model AUC - baseline AUC). It is NaN on the model row.
- Pass needs all of:
  - at least `min_test_dates` dates
  - both `gain_tstat` >= `min_tstat`
  - model `drop_flagged` > 0 and >= 1.5 x `drop_rest`
- On failure, flags use the `vol_63` rank.

## Jump warning

**Question** (test plan: `docs/JUMP_TEST.md`): will a stock move more than 5%, either way, in one day at the closes t+2 to t+6?

**Filing dates** are 8-K filings with item 2.02 from data.sec.gov, saved as `earnings.csv`, which is in git (`ticker,date`). `ciks.csv` (`ticker,cik`) maps tickers: the universe, and watchlist names whose number was checked against data.sec.gov. `SEC_USER_AGENT` overrides the User-Agent. At most 8 requests a second. A ticker that fails keeps its old rows.

| earnings column | definition at t (positions in the calendar; a filing counts from the first trading day on or after it) |
|---|---|
| esize | mean absolute close[p+1]/close[p-1] - 1 of the last 4 filings p (at least 2), known at p+1 |
| since | trading days since the last such p+1 |
| due5 | 1 if some past filing p + 252 is 1 to horizon + 3 days after t, else 0 |

Filings before the first or after the last calendar date are dropped. Stocks without filings are NaN.

- Added inputs: `max5` = largest absolute daily return of 5 days / std of 63; `due5size` = due5 x esize / vol_63.
- Rivals: `vol_63`; `hand2` = vol_63 x (1 + due5); `hand3` = vol_63 x (1 + 2 due5); `hand_max` = max(2.5 vol_63/sqrt(252), due5 x esize).
- Model: HistGradientBoostingClassifier (depth 3, rate 0.05, 150 rounds, leaf 200, seed 0) on per-date ranks minus 0.5 of rows with all inputs. Test every `jump_horizon` days, starting `min_train` days after the first date with complete inputs, refit every `test_size`; training rows every `train_step` days, at positions <= s - embargo - jump_horizon - 2.
- Gate dates: all test dates before the AI era.
- Gate: at least `min_test_dates` dates and paired per-date AUC gain over every rival with t >= `jump_min_tstat`. On failure flags use `hand2` and the text says so.
- Flags: top fifth today. `jump_prob` is NaN if the gate fails.

**Synthetic.** In `make_prices("jump")` each stock has its own volatility and earnings-move size. `make_earnings(prices, seed)` gives the matching dates for the full panel. The CLI uses `synthetic.CONFIG` and the app `demo.CONFIG`, so every synthetic test date counts.

## Database

- One file, `data/bounce_back.db`, with every table in `schema.py`. `screening_tables.py` and `modelling_tables.py` write to it. `screen_runs.model_run_id` refers to `model_runs`; `run_id` always means a screening run.
- The app saves real prices only, and only when opened at a local address. `View.run_id` is None when nothing is saved.
- An identical run is saved once. A failed save shows a warning and never stops a page.
- `modelling_tables.DETAIL_TABLES` hold only the run with `has_details = 1`. Other tables keep every run.
- Changing a table means raising `schema.VERSION`. An older file is refused, never altered.
- Dates are `YYYY-MM-DD`, times are UTC, true and false are 1 and 0, missing is NULL.

## Presentation

**ui/assets:** `logo.svg` (bbt, in the sidebar) and `icon.svg` (browser tab).

**ui/theme.py:** `TOKENS` (one palette per key), `SCHEMES` (Teal, Blue, Plum; each names its light and dark key), `CONFIG`, `finish(fig, mode, title, subtitle="", synthetic=False, height=420)`.

**ui/appearance.py:** `picker() -> Look(mode, text_size, explain)` draws the sidebar controls, where `mode` is a key of `TOKENS` and `text_size` one of `TEXT_SIZES`, starting with `STARTING_SCHEME` (Blue) and `STARTS_DARK`; `apply(look) -> bool` sets Streamlit's theme and says whether a rerun is needed. The theme is shared by everyone on the same server.

**ui/charts:** pure functions returning `go.Figure`, each with keyword-only `mode="light", synthetic=False`, where `mode` is a key of `TOKENS`: `treemap, daily_moves, dependence, price, lines, scatter, fingerprint, heatmap, risk_fifths, ic_history, hit_rates, news_tone, roc, precision_recall, calibration, shap_beeswarm, shap_scatter, shap_waterfall, scenario_values, value_by_growth, value_grid, learned_map, learned_maps, learned_curve, search_tries, input_gains`. Empty input gives a figure with one sentence, never an exception.

**watchlist.txt:** any Yahoo symbols. Only `universe.txt` trains, tests and ranks. Watchlist names outside it are loaded separately, with the yardsticks of `exposure.py` (`Dataset.extra_prices`, `extra_close`) and show prices only (`View.prices_only`).

**ai_group.txt:** same format as `watchlist.txt`; chosen with hindsight, and the app says so.

**ui/styles.py:** `page_css(mode)`; `menu_icons_css(icons)` draws one Material Symbols icon beneath each tab of the page menu, in the order of `PAGES` in `app.py`. The labels hold no icon, so addresses such as `?page=Stock` stay short.

**app_pages/sidebar.py:** source, refresh, find a stock, watchlist with whole-list switching and saving, the tests' answers (`guide.answers`) and facts about the data.

**app_pages/selected_stock.py:** one selection for the whole app, `ticker` in the session and the address. `picker(view) -> str` draws the choice on Stock, Valuation (real prices only) and Models; `current(view) -> str` reads it anywhere; `line(view, page)` names it beneath the menu and says what the page covers, from `APPLIES_TO`, which needs an entry for every page.

**App:** pages Market, Today, Watchlist, Screener, Stock, Compare, Valuation, Models, Visualizations, Evidence, Equations; `REAL` first, then `DEMO`, at a local address; only `DEMO` anywhere else, with no downloads and nothing saved; `analyse` is cached and `recommend` reruns without refitting.
