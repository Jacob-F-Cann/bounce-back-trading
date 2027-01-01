<img src="ui/assets/logo.svg" alt="bbt logo: a ball bounces off the two b's and shoots up past the t" width="220">

# Bounce Back Trading: Stock Risk & Opportunity Profiler

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bounce-back-trading.streamlit.app)

A learning project. Despite the name, it never trades. It screens US stocks, tests whether simple classifiers have any out-of-sample edge, and gives two warnings: a jump warning and a volatility warning. There is no order or broker code. Output is research only.

## Results

Scope: 240 US stocks, prices from January 1993. Models learn from, and are judged on, outcomes known before 30 November 2022, the day ChatGPT was released. Later dates, the "AI era", never train a model or count towards a pass. They are scored separately as a caution. The rules were written before the run: `docs/LONG_HISTORY_TEST.md`.

- **5% day warning: PASS.** Will a stock move 5% or more, up or down, in one day during the next week? 837 weekly test dates, 2006 to 2022. Of 100 flagged stocks 28 did, against 27 with the best simple rule and 7 of the stocks not flagged. The gain over simple rules is consistent but small. It says nothing about direction.
- **Volatility warning: PASS.** Will a stock be among the fifth that swing most over the next month? 267 test dates. AUC 0.912, against 0.902 for 1-year volatility. 69 in 100 flagged stocks were, against 67 with the simple rule.
- **Return model: passes narrowly, not used.** 339 test dates: mean IC 0.023, t = 2.23, needed 2.0, AUC 0.508. It favours volatile stocks, and a list of today's survivors flatters those. Holding it back was decided after seeing the result. The ranking uses the screen, which is not proven predictive.
- **Caution, AI era:** the 5% day model still ranks well (AUC 0.840) but its chances are too low for AI stocks. For frothy stocks in the AI group it said 28% and 36% happened. `ai_group.txt` holds 43 names picked today with hindsight.

Earlier tests, on models trained on other dates, stay on record:

- 5% day, trained on 2022 onward, tested once on 2025-2026: PASS (below).
- Return model on 2023 to 2026 only: NO EDGE. 41 test dates, mean IC 0.061, t = 1.40.
- Volatility, one-time test on 65 stocks, 2021 to 2026: NOT PROVEN against the 1-year volatility rule (AUC 0.872 vs 0.868, t = 1.38, needed 2.0).

Tried and dropped: these did not beat simple rules on 2023-2024 (frothy: 20% or more above the 200-day average): 15% drops in frothy stocks; frothy stocks that keep beating others; frothy stocks losing their 50-day trend; 10% drops; rebounds after falls; one-week reversal; returns after earnings; 3-month winners. Three related questions (an 8% day, a shock relative to usual volatility, a jump in volatility) looked promising but were not taken to a final test.

## Jump warning

Question: will a stock move 5% or more, up or down, in a single day at any close from t+2 to t+6?

- Design: 12 questions were tried on 2023-2024, each with a logistic and a boosted-tree model. The chosen model is gradient boosting (depth 3, 150 rounds, learning rate 0.05, leaf 200) on per-date ranks of eight inputs, retrained every 63 trading days on all earlier rows.
- Inputs: `vol_63`, `vol_252` (3- and 12-month volatility), `range_21` (average daily high-low range), `max5` (largest one-day move in 5 days, in volatility units), `esize` (typical size of the last 4 earnings-day moves), `due5` (1 if an earnings filing is expected in the window), `due5size` (due5 x esize / vol_63), `since` (trading days since the last earnings move). An expected filing date is last year's filing plus 252 trading days.
- Rivals: `vol_63`; `vol_63 x (1 + due5)`; `vol_63 x (1 + 2 due5)`; `max(2.5 daily sigmas, usual earnings move if due)`.
- Pass mark: the AUC gain over every rival must have t of at least 3.0. It was raised from 2.0 because many questions were tried.
- Long-history test, the model the app uses now: `docs/LONG_HISTORY_TEST.md`.
- First test, on a model that learned from 2022 onward: 99 weekly test dates, 2 January 2025 to 16 December 2026, run once. 16 in 100 stock-weeks had a 5% day. The tables below are from this test.
- `docs/JUMP_TEST_2027.md` plans a test on 2027 dates. Its rules are for the model the app uses now, and it can run from January 2028.

| Scorer | AUC | Top fifth had a 5% day | Model's AUC gain (t) |
|---|---|---|---|
| Model | 0.844 | 45 in 100 | |
| vol_63 x (1 + due5) | 0.826 | 43 in 100 | 0.019 (9.27) |
| max(2.5 daily sigmas, usual earnings move) | 0.820 | 44 in 100 | 0.025 (7.17) |
| vol_63 x (1 + 2 due5) | 0.815 | 41 in 100 | 0.030 (10.77) |
| vol_63 | 0.807 | 43 in 100 | 0.038 (8.02) |

How it did on parts of the list (same dates; the model was not tuned on these):

| Stocks | Any stock had a 5% day | Top fifth | Rest | AUC, model vs vol_63 x (1 + due5) |
|---|---|---|---|---|
| AI group | 42 in 100 | 67 | 35 | 0.779 vs 0.753 |
| Not AI | 11 in 100 | 28 | 6 | 0.807 vs 0.785 |
| Frothy | 29 in 100 | 63 | 20 | 0.829 vs 0.810 |
| Frothy and AI | 49 in 100 | 64 | 44 | 0.759 vs 0.721 |

"Top fifth" is taken within each part. The warning is a caution only: it never changes rank.

## Return model

- Label: for date t, the stock's return from the close of t+1 to the close of t+22, minus SPY's over the same window. `beat` is 1 if that excess is positive.
- Features: 11 per-date percentile ranks. The logit's scaler is fitted inside each training fold.
- Walk-forward: expanding training window. Each test block is 63 days; test dates are 21 days apart, so no test label overlaps another. Training labels end at least 5 days before each test block (purge and embargo).
- Baselines: the same screened rows are scored by 12-1 month momentum and by the screen score.
- Checks, all required for `has_edge`: at least 24 test dates; IC t of at least 2.0; model mean IC above both baselines; model top-20% excess return after 10 bp per side costs above zero.
- Screen (every run): every feature defined (about one year of history), median daily dollar volume of at least $10M, 63-day volatility at most 80%, drawdown from the 252-day high no worse than -50%.
- The ranking uses the screen only, and `prob_beat` is blank, unless `has_edge` is true and `Config.trust_return_model` is on. "NO EDGE" is a valid result.

## Volatility warning

Question: will a stock be among the most volatile fifth of the list over the next 21 trading days?

- Model: logistic regression on `vol_21`, `vol_63`, `vol_252` and `range_21`.
- Simple rules it must beat: 3-month volatility or 1-year volatility.
- Design: features and settings were chosen on test dates from 2015 to 2020. `Config.risk_design` keeps those years out of the gate.
- The flags are a caution. They never change ranking and are not a return forecast.

## Quick start

Requires Python 3.12 or newer: `uv venv && uv pip install -e ".[dev]"`.

Synthetic demos (fake data; every output says `SYNTHETIC DATA`):

```
.venv/bin/stockrec evaluate --synthetic noise
.venv/bin/stockrec evaluate --synthetic signal
.venv/bin/stockrec evaluate --target risk --synthetic risk
.venv/bin/stockrec evaluate --target jump --synthetic jump
.venv/bin/stockrec recommend --synthetic noise
```

Tests and lint:

```
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
```

Streamlit app (run it yourself; it starts a local web server):

```
.venv/bin/streamlit run app.py
```

Pages: Market, Today, Watchlist, Screener, Stock, Compare, Valuation, Models, Visualizations, Evidence, Equations. The sidebar finds a stock from any page, switches or saves the watchlist, shows what the tests say, and sets the colours, text size and explanations. A line beneath the menu names the selected stock and says whether the page is about it; Stock, Valuation and Models share that choice. Market starts with a short guide, and Models has the ROC, precision-recall, calibration and SHAP charts. Visualizations explains each modelling approach (linear, boosted trees, random forest, neural network, blend) with diagrams and maps of what it learns from one made-up example, then shows how each scored in the model searches for 5% days and for high volatility. Evidence also shows the price range test: eight learned models against the simple range on the Stock page, none in use (`docs/PRICE_RANGES.md`). Stock shows how far a stock has moved around its results, beside its usual range. Watchlist groups names that move together and shows what each depends on, such as gold or the US dollar. Compare can show returns in Canadian dollars. Valuation uses the latest four quarters from Yahoo and SEC filings, and shows the source of each figure. Equations has the formula and assumptions behind every number. On your own computer it opens on "Real prices": yfinance downloads current prices, in under a minute, and each run is saved to `data/*.db`. The analysis is kept in `data/analysis.pickle`, so the app restarts in a second or two until prices or code change. "Simulated prices" is the second choice, and the only one in the online app (see "Host it"). It starts dark and blue; "Appearance" in the sidebar has a light mode and two other colour schemes. "High volatility" marks the fifth of stocks expected to swing most over the next month. "5% day likely next week" marks the fifth most likely to move 5% or more in a day, up or down. "Frothy" (20% or more above the 200-day average) is a description, not a warning.

Real data. Edit `watchlist.txt` (your names) and `universe.txt` (the screened list): one Yahoo symbol per line, `#` starts a comment. Only `universe.txt` trains, tests and ranks. Other watchlist names (ETFs, Canadian stocks, crypto) show prices, and a valuation if they report in US dollars. Filing dates (`earnings.csv`) are in git; run `update-earnings` about once a month and commit the result. The SEC asks for a contact in the User-Agent: set `SEC_USER_AGENT` to your own. Then, in this order:

```
export SEC_USER_AGENT="your name and contact"
.venv/bin/stockrec update-earnings  # SEC filing dates into earnings.csv
.venv/bin/pytest -m network         # checks live prices and news
.venv/bin/stockrec evaluate         # return model; appends a row to artifacts/trials.csv
.venv/bin/stockrec evaluate --target risk
.venv/bin/stockrec evaluate --target jump
.venv/bin/stockrec recommend        # ranks names; also fetches news into data/headlines.csv
```

## Saved past scores

The tests use only outcomes known before 30 November 2022, so their scores do not change from day to day. `past_scores/` keeps them (model, date, ticker, chance and fold; no prices or outcomes), and the app loads them instead of refitting hundreds of models. It still works out every outcome and verdict from current prices, and it still fits today's models. `stockrec evaluate` and `stockrec recommend` never use the saved scores.

After a change to `universe.txt` or to the scoring code (listed in `src/stockrec/past_scores.py`), the app ignores the file and refits everything, and a test fails until you run `.venv/bin/stockrec save-scores` and commit the result. Run it too after `update-earnings` adds older filings.

## FinBERT headline tone (optional)

[FinBERT](https://huggingface.co/ProsusAI/finbert) is a language model trained on financial text. The Stock page shows its reading of each headline, from -1 (negative) to +1 (positive), beside the simpler word-list score. It is about 600 MB with PyTorch, so it is not a dependency and the public site does not use it:

```
uv pip install torch transformers
.venv/bin/hf download ProsusAI/finbert config.json tokenizer_config.json special_tokens_map.json vocab.txt model.safetensors --revision 0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031
```

It judges the wording of a headline, which may be about another company. It does not predict prices, and it never changes a rank or a model. Testing whether it could needs months of dated headlines, which `stockrec snapshot-news` collects in `data/headlines.csv` each time it runs. Its licence is non-commercial (CC BY-NC-SA 4.0).

## Query the saved data

When you open the app on your own computer and load real prices, it saves to one SQLite file, `data/bounce_back.db`. The demo is never saved. Neither is anything on the public site, where it would record visitors' choices.

**The stocks.** One run is saved for each new price date, price refresh or watchlist.

| Table or view | Contents |
|---|---|
| `screen_runs` | Date, watchlist, settings, the model run behind it (`model_run_id`), and whether each ranking or flag came from a model or a simple rule |
| `screened_stocks` | Every stock in a run: rank, screen checks, scores, warnings, returns, volatility, reasons |
| `prices` | Daily prices from the first saved run on |
| `filters`, `filter_matches` | Screener filters you used, and the stocks that matched |
| `comparisons`, `compared_stocks`, `compared_pairs` | Compare page: returns, worst falls, correlations |
| `selections` | Stocks you opened or picked on the Screener chart |
| `latest_ranking` (view) | The newest run, in rank order |
| `performance_since` (view) | How each ranked stock has done since, against SPY. Empty until there are two later price dates |

**The models.** `model` is `jump` (5% day), `risk` (volatility) or `return`. `era` is `history` (decides pass or fail) or `ai` (a caution only).

| Table | Contents |
|---|---|
| `model_runs` | Data range, settings, package versions and a hash of the code |
| `model_tests`, `test_checks`, `test_metrics` | Results of each test, next to the simple rules the model must beat |
| `today_scores`, `shap_values` | Each model's score for each stock, and why. Includes models the app does not use |
| `model_inputs` | Inputs and outcomes for every training and test date |
| `training_dates` | The dates that trained today's models |
| `predictions`, `results_by_date` | Each out-of-sample prediction with what happened, and scores per test date |

The last three rows of that table cover the newest run only (`has_details = 1`), which keeps the file near 140 MB. Everything else is kept for every run. The comments in `schema.py` explain the columns. Earlier versions saved two files, `screening.db` and `modelling.db`; the app leaves them alone and no longer reads them.

Open it with `sqlite3 -header -column data/bounce_back.db`, or in Python with `pandas.read_sql_query(sql, sqlite3.connect("data/bounce_back.db"))`. Examples:

```sql
-- Best-ranked stocks without a volatility warning
SELECT rank, ticker, final_score, vol_63 FROM latest_ranking
WHERE passed AND NOT risk_flag LIMIT 10;

-- Have the top 20 beaten SPY since each run?
SELECT asof, until, AVG(excess_return) FROM performance_since
WHERE rank <= 20 GROUP BY run_id;

-- When the 5% day model said 30%, how often did it happen?
SELECT ROUND(probability, 1) AS said, COUNT(*) AS n, AVG(happened) AS happened
FROM predictions WHERE model = 'jump' AND era = 'history' GROUP BY said;

-- Today's ranking beside the 5% day score
SELECT s.ticker, s.rank, t.probability
FROM latest_ranking s
JOIN screen_runs r USING (run_id)
JOIN today_scores t USING (model_run_id, ticker)
WHERE t.model = 'jump'
ORDER BY t.probability DESC LIMIT 10;
```

Runs that share price dates are not independent, so many good runs in a row are not much evidence. Trying many queries until one looks good is the same trap as testing many models.

## Earlier versions

The first version of this project, an event study of price drops with its own dashboard, is kept as it was on the branches `connor-initial` and `dashboard-v1`.

## Host it on Streamlit Community Cloud

The app is live at https://bounce-back-trading.streamlit.app. To set up another copy: at share.streamlit.io, choose "Create app" and enter:

- Repository `Jacob-F-Cann/bounce-back-trading`, branch `main`, main file path `app.py`.
- Python 3.12 under "Advanced settings". `uv.lock` pins the package versions; run `uv lock` after changing dependencies.

What to expect:

- After a push, reboot the app from its menu at share.streamlit.io. Until then the host can mix new and old code and show an error.
- Opened anywhere but a local address, the app has only simulated prices: real tickers whose prices are invented by `src/stockrec/demo.py`. It downloads nothing from Yahoo or the SEC, and saves nothing. Every page and chart says `SYNTHETIC DATA`.
- Yahoo's data is meant for personal use, so no price file is in this repository and none is shown online. Run the app on your own computer for real prices.
- The app sleeps after 12 hours without visitors. Anyone can wake it from the link.

## How it works

```
universe.txt + watchlist.txt
        |
  data.py ---- prices (cached in data/cache)
  earnings.py ---- filing dates from SEC 8-K item 2.02 (earnings.csv)
        |
  features.py ---- features and forward labels (the only look-ahead)
        |
  screen.py ---- hard screens + screen_score
        |
  model.py ---- walk-forward logit, out-of-sample probabilities
        |
  evaluate.py ---- IC, top-20% excess return, has_edge gate
        |
  risk.py, jump.py ---- volatility and jump warnings; gated, display only
        |
  recommend.py ---- ranking: model if it passes and is trusted, else screen
        |  (interest from watchlist correlation; news, risk, jump are display only)
        |
  cli.py / app.py ---- output
        |
  schema.py, screening_tables.py, modelling_tables.py ---- real runs saved by the app (data/bounce_back.db)
```

- `config.py`: settings in one frozen dataclass, and the feature lists.
- `data.py`: ticker files, adjusted prices, parquet cache.
- `earnings.py`: SEC filing dates, and expected next dates for the jump warning.
- `synthetic.py`: fake prices, headlines and earnings for offline runs and tests.
- `demo.py`: simulated prices under real tickers, for the online app.
- `features.py`: rolling features and forward labels.
- `screen.py`: hard screens and a 0 to 1 score.
- `model.py`: walk-forward splits, logit and gradient boosting.
- `explain.py`: SHAP values and interactions of every model.
- `evaluate.py`: metrics, baselines, the four checks, report text.
- `risk.py`: volatility warning test, report and flags.
- `jump.py`: jump warning model, rivals, gate, report and flags.
- `diagnostics.py`: ROC, precision-recall and calibration tables from finished tests.
- `news.py`: headline fetch, VADER scoring, snapshots (display only).
- `finbert.py`: optional FinBERT tone (display only).
- `recommend.py`: interest, ranking, end-to-end pipeline.
- `reasons.py`: the plain-language reasons shown for each stock.
- `views.py`: look-back calculations for display.
- `exposure.py`: groups that move together, and what each name depends on (display only).
- `currency.py`: US and Canadian listings in one currency (display only).
- `sec.py`: downloads from the SEC, for `earnings.py` and `sec_accounts.py`.
- `accounts.py`: company accounts from Yahoo and measures of quality.
- `sec_accounts.py`: accounts from SEC filings, which fill Yahoo's gaps and are compared with it.
- `valuation.py`: value of a share under stated assumptions, and the growth its price implies (untested, display only).
- `schema.py`: every table of the app's SQLite file; `screening_tables.py` and `modelling_tables.py` save to it.
- `database.py`: the SQLite helpers they share.
- `cli.py`: the commands.
- `app.py`: the Streamlit entry point. `app_pages/` has one module per page, plus loading and shared sections.
- `ui/`: theme, shared components and Plotly figure builders; presentation only.

## Commands

- `stockrec evaluate [--target return|risk|jump] [--era history|ai|sealed] [--from DATE] [--to DATE] [--synthetic ...]`. Jump uses the boosted-tree model; the others use the logit. `--to` cuts prices before any feature or label is built. `--from` drops earlier test dates only. `--era ai` scores the AI era, as a caution. `--era sealed` is the one final test on 2027 dates, which nothing else scores (`docs/JUMP_TEST_2027.md`). It refuses to run before January 2028.
- `stockrec update-earnings`: SEC filing dates. A ticker that fails keeps its old rows.
- `stockrec recommend [--top N] [--no-news]`, `stockrec snapshot-news [--if-due]`. With `--if-due` it collects only if nothing has been collected since the last 18:00 in New York, so a scheduler can call it every hour.
- `stockrec save-scores` refits every past test and writes `past_scores/`.
- Real `evaluate` runs of any target append to `artifacts/trials.csv`.

## Synthetic check

Quoted from real runs with fixed seeds. Synthetic data, so these say nothing about real stocks.

- `evaluate --synthetic noise` (no planted edge): NO EDGE. Model IC -0.0080 vs momentum 0.0406 and screen 0.0248; t = -0.32.
- `evaluate --synthetic signal` (planted edge): EDGE DETECTED. t = 9.28; model IC 0.2000 vs 0.0494 and 0.0509.
- `evaluate --target risk --synthetic risk`: RISK MODEL PASSES. AUC 0.806 vs 0.774 for 3-month volatility.
- `evaluate --target risk --synthetic noise`: RISK MODEL NOT PROVEN. AUC 0.534 vs 0.497.
- `evaluate --target jump --synthetic jump`: JUMP MODEL PASSES. AUC 0.802 vs 0.687 for 3-month volatility. Flagged stocks: 43 in 100 had a 5% day, against 12 in 100 of the rest.
- `evaluate --target jump --synthetic noise`: JUMP MODEL NOT PROVEN; flags use the simple rule. AUC gain over 3-month volatility t = -2.34.
- `recommend --synthetic noise`: NO EDGE; ranking uses the screen only.

Nothing was designed on fake data, so the synthetic jump runs count every test date for the gate. The noise runs find no edge and the signal runs find the planted one.

## Limitations

- Survivorship bias: tickers are today's names, not each past date's members. A company had to last up to 30 years to be here, so returns are flattered and real drop rates may be higher. In 1994 only about 150 of the 240 were trading.
- With hundreds of test dates a tiny gain can pass. Read the size of the gain, not only the verdict.
- Models stop learning in November 2022, so they may fit today's market less well.
- Item 2.02 filings begin in August 2004, so the 5% day model has no earlier dates.
- Earnings filing dates can lag the announcement. Expected dates are last year's filing plus 252 trading days.
- Multiple testing: each real run is logged. The t thresholds hold for one predeclared test only.
- Costs are simplified: a flat 10 bp per side on top-20% turnover.
- yfinance is unofficial. Prices are restated after splits and dividends, so the cache is rebuilt, not appended.
- Sentiment is display-only and never changes rank. News history is short.
- Interest (correlation with your watchlist) is a preference, not a forecast. Its weight is 0.3.
- The models use no company accounts. The Valuation page does, but only to describe. SEC filings carry filing dates, so a fair test is possible later (`docs/ROADMAP.md`, phase 4).

## Ideas for later

`docs/ROADMAP.md` sets out the next phases, and `docs/NEWS_TEST.md` fixes the news test's rules in advance. Also: point-in-time fundamentals and universe membership, and a new volatility design tested on new data.

## Disclaimer

Not financial advice. It does not place trades.
