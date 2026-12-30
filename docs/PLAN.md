# Build plan

> History: these are the original build prompts. Their line limits no longer apply; see Code quality in `CLAUDE.md`.

## 1. Decisions

| Topic | Decision |
|---|---|
| Label | Features use data up to close *t*. Enter at close *t+1*, exit at close *t+1+H*. `beat = 1` if the stock's return exceeds the benchmark's over the same window. |
| Horizon | H = 21 trading days, declared up front and not tuned. |
| Universe | About 60 liquid US large caps in `universe.txt`, plus the user's `watchlist.txt`. Benchmark is SPY. Names chosen today are survivorship-biased, so portfolio results are measured against the equal-weight *same* universe. |
| Model features (11) | `ret_5, ret_21, ret_63, mom_12_1, vol_21, vol_63, dist_sma_200, drawdown_252, rsi_14, volume_trend, beta_126`. All are price-scale invariant. They are converted to per-date percentile ranks before modelling because the label is relative. |
| Hard screens | Complete history; median 21-day dollar volume >= $10M; `vol_63` <= 80%; drawdown from 252-day high no worse than -50%. |
| No "price >= $5" screen | Historical prices are adjusted for *later* splits. A price floor would drop past winners using future information. Dollar volume is split-invariant. |
| Soft screen score | Mean percentile rank of momentum, low volatility, distance above the 200-day average, and shallow drawdown. |
| Interest | Watchlist names score 1. Others score their highest 126-day excess-return correlation with a watchlist name. This is a *preference*, shown separately from the signal and blended with weight 0.3. |
| Model | Standardised logistic regression is the only model that can drive recommendations. `hgb` (HistGradientBoosting) is available in `evaluate` for learning only. |
| Validation | Expanding walk-forward, about 3 years minimum train, yearly refit, purge of H+1 days plus a 5-day embargo. Test dates are H days apart, so test labels do not overlap and the t-stat is not inflated. |
| Baselines | 12-1 momentum rank, screen score, and base-rate probability (Brier only). |
| Metrics | Per-date rank IC and its t-stat, AUC, Brier, top-quintile excess over equal weight, gross and net of 10 bps per side. |
| **Has edge** | All four must hold: at least 24 test dates; model IC t-stat >= 2; mean model IC above *both* baselines; top-quintile net excess > 0. Otherwise the report says NO EDGE and ranking uses the screen only. |
| Multiple testing | t >= 2 is valid for one predeclared test. Each real-data `evaluate` run appends to `artifacts/trials.csv`, and the report prints the trial count. |
| Sentiment | VADER with a small finance lexicon. Displayed only, never in the score or the features. Headlines are snapshotted for possible future use. FinBERT is a README mention. |
| Fundamentals | Out of v1. Free fundamentals are current snapshots, so they cannot be backtested honestly. |
| Model persistence | None. `recommend` re-evaluates and refits each run, so a stale model cannot bypass the gate. |

**Synthetic null.** In `noise` mode all tickers share the same beta (1), the same idiosyncratic volatility and zero alpha. Varying any of these creates a real, learnable cross-sectional effect, and the null would not be null.

**Planted signal.** A persistent latent factor raises volume today and drift on *later* days. It shows up in `volume_trend`, which neither baseline uses, so the model must find it.

## 3. Stages

Run them in order. Stage 5 depends only on stage 1, so it can run in parallel with stages 2 to 4. Before stage 1, create the directory, run `git init`, and write `docs/CONTRACT.md` from section 2.

---
### Stage 1: Scaffold and guardrails (haiku)

```
Work in the repository root. Read docs/CONTRACT.md first; it is the source of truth. This is a small learning project that screens and ranks stocks. It never trades.

GOAL: create the project scaffold. No pipeline logic.

CREATE:
1. pyproject.toml: hatchling build, package `stockrec` in src/, requires-python >=3.11.
   Dependencies: pandas>=2.2, numpy, scikit-learn>=1.4, scipy, pyarrow, yfinance, feedparser, vaderSentiment, streamlit, matplotlib.
   Optional extra `dev`: pytest, ruff, nbclient, nbformat, ipykernel.
   Script: stockrec = "stockrec.cli:main".
   Ruff: line-length 100, lint select E,F,I,B,UP. Pytest: testpaths ["tests"], marker "network: needs internet", addopts "-m 'not network'".
2. src/stockrec/__init__.py (docstring only) and src/stockrec/config.py exactly as in the contract, FEATURES in the contract's order. Do not create other modules, not even stubs.
3. universe.txt: about 60 liquid US large caps across all 11 sectors, grouped by "# Sector" comment lines, with a first comment saying the list was picked today and is therefore survivorship-biased. Use yfinance symbols (BRK-B). Exclude SPY.
   watchlist.txt: AAPL, MSFT, COST and a comment telling the user to edit it.
4. .gitignore: Python, venv, .ruff_cache, .pytest_cache, .ipynb_checkpoints, data/, artifacts/.
5. .github/workflows/ci.yml: on push and pull_request, matrix Python 3.11 and 3.13, install ".[dev]", run ruff check ., ruff format --check ., pytest.
6. CLAUDE.md, under 60 lines, with these rules for AI contributors:
   - docs/CONTRACT.md defines schemas and signatures; change it in the same commit as any interface change.
   - Respect the line budgets; src stays under 1000 lines. No new modules, scripts, base classes, registries or config layers without the user's request. Prefer deleting code.
   - Never add order placement or broker integration.
   - Anything at date t uses only data known at the close of t. Never back-fill, use negative shifts outside make_labels, or fit on test dates.
   - Never loosen the has_edge gate, change seeds, or weaken a test to get a pass. "No edge" is a valid result.
   - Sentiment is display-only until enough snapshots exist.
   - Synthetic output must say SYNTHETIC DATA.
   - Commands: install, test, lint, run.
7. tests/test_config.py: FEATURES has 11 unique names; test_size is a multiple of horizon; Config is frozen.

DO NOT TOUCH: docs/CONTRACT.md. Do not write README.md, app.py or the notebook. Do not commit.

ACCEPTANCE (create a .venv with uv if needed):
  uv venv && uv pip install -e ".[dev]"
  .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest
Report the commands run, their results, and any deviation.
```

---
### Stage 2: Price loading and synthetic data (sonnet)

```
Work in the repository root. Read CLAUDE.md and docs/CONTRACT.md first; the contract's schemas and signatures are binding. Use .venv/bin/python.

GOAL: implement src/stockrec/data.py (max 100 lines) and src/stockrec/synthetic.py (max 100 lines), with tests/test_data.py and tests/test_synthetic.py. Touch nothing else.

data.py
- read_tickers: strip whitespace, ignore blanks and # comments (including inline), uppercase, dedupe preserving order.
- load_prices: always include cfg.benchmark. Cache one parquet file per ticker in cache_dir; a file older than max_age_hours is stale. Download all missing or stale tickers in one yf.download call (start=cfg.start, auto_adjust=True, group_by="ticker", progress=False). Redownload full history rather than appending, because adjusted prices are restated after splits and dividends; say so in a comment.
- Drop rows with NaN close. Drop any bar dated today in America/New_York, since it may be incomplete.
- A ticker with no data: logging.warning and skip. If its download failed but a stale file exists, use that file and warn. Missing benchmark: raise ValueError with a clear message.
- Handle the single-ticker case. Keep a private function that converts yfinance output to the contract panel so it can be tested offline.

synthetic.py
- Business-day calendar ending 2024-12-31, using np.random.default_rng(seed). No other randomness.
- Market daily returns: normal, mean 0.0003, std 0.01. The benchmark SYN_MKT is the market itself.
- Every stock: beta exactly 1, identical idiosyncratic std 0.018, zero alpha. Do not vary these by ticker: that would create real cross-sectional predictability and break the null. Put this in a comment.
- Each stock has a latent AR(1) signal s (phi 0.97, stationary unit variance). Volume = base x lognormal noise x exp(0.5*s[t]).
- mode "signal": return on day t includes 0.002*s[t-1]. mode "noise": the signal still moves volume but does not affect returns.
- Base price about 50 to 150 and base volume high enough that dollar volume is normally above $10M. Build plausible open/high/low with high >= max(open, close) and low <= min(open, close).
- make_headlines: 0 to 6 per ticker from a short list of positive, negative and neutral templates, published within 10 days before asof, every title starting "[SYNTHETIC] ", publisher "synthetic", unique url values.

TESTS
- read_tickers edge cases. Loader with yf.download monkeypatched: multi-ticker, single ticker, empty ticker skipped, missing benchmark raises, fresh cache avoids a second download, today's bar dropped. Never use the network in unmarked tests.
- Synthetic: schema matches the contract, same seed gives identical output, different seeds differ, OHLC is consistent, prices positive.
- Planted signal: correlation of s[t-1] proxy (log volume at t-1, demeaned by ticker) with the stock's return minus the market at t is clearly positive in signal mode and near zero in noise mode.
- make_headlines: schema and prefix.

ACCEPTANCE: .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest
Do not commit. Report results, line counts and any deviation.
```

---
### Stage 3: Features, labels and screen (sonnet)

```
Work in the repository root. Read CLAUDE.md and docs/CONTRACT.md first; the contract's definitions are binding. Use .venv/bin/python. Use stockrec.synthetic.make_prices for test data.

GOAL: implement src/stockrec/features.py (max 110 lines) and src/stockrec/screen.py (max 60 lines), with tests/test_features.py and tests/test_screen.py. Touch nothing else.

features.py
- Work in wide form (dates x tickers) and stack to the panel at the end. Vectorised pandas; no per-ticker loops.
- Apply the contract's gap rule. Rolling windows require the full window. Use pct_change(fill_method=None).
- Return the full grid (calendar x non-benchmark tickers) including NaN rows; check that stacking does not drop them.
- Convert +/-inf to NaN (for example, volume_trend with zero volume).
- make_labels is the only place in the project allowed to look forward. Entry is close[t+1], exit is close[t+1+horizon], for both stock and benchmark. beat is NaN whenever excess_ret is NaN; do not let a NaN comparison become 0.

screen.py
- pass_history: all FEATURES and dollar_vol_21 are non-null. Other pass columns are False on NaN. passed is the AND of the four.
- screen_score: per-date percentile ranks, among pass_history rows only, of mom_12_1, negative vol_63, dist_sma_200 and drawdown_252, then averaged.

TESTS (the leakage tests are the most important in the project)
- Truncation: for several cut dates, features from prices[date <= cut] equal the full-data features on dates <= cut. Same for the screen.
- Future corruption: multiply all prices after the cut by random noise; features on or before the cut are unchanged.
- Label timing: on a small hand-built price table, check exact excess_ret, beat and label_end, that close[t] itself does not affect the label at t, and that the last horizon+1 dates are NaN.
- Scale invariance: multiply one ticker's OHLC by 0.1 and its volume by 10; features unchanged within tolerance. This guards against split-adjustment leakage.
- Hand-computed values for ret_5, drawdown_252, rsi_14 (all-up gives 100, flat gives 50) and beta_126 (a copy of the benchmark gives 1).
- Gaps: a 3-day gap is filled; after a 10-day gap features become NaN; a late-listed ticker has NaN until its windows fill.
- Screen: each criterion fails on its own when its threshold is crossed; screen_score stays within [0,1].

ACCEPTANCE: .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest
Do not commit. Report results, line counts and any deviation.
```

---
### Stage 4: Model and honest evaluation (sonnet)

```
Work in the repository root. Read CLAUDE.md and docs/CONTRACT.md first; schemas, signatures and the "Split arithmetic" section are binding. Use .venv/bin/python.

GOAL: implement src/stockrec/model.py (max 120 lines) and src/stockrec/evaluate.py (max 150 lines), with tests/test_model.py and tests/test_evaluate.py. Touch nothing else.

model.py
- rank_features: keep FEATURES only, drop rows with any NaN, then per-date percentile rank minus 0.5.
- walk_forward_splits: follow the contract exactly. ValueError if test_size is not a multiple of horizon. Return [] if history is too short. Drop folds without test dates.
- build_model: "logit" = StandardScaler + LogisticRegression(alpha=10, max_iter=1000); "hgb" = one-step Pipeline with HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=0). No hyperparameter search. ValueError on other names.
- predict_oos: a fresh model per fold, trained only on fold.train_dates rows with non-NaN beat. Predict every complete row on the test dates. Empty but correctly typed frame if there are no folds.
- fit_final: logit on all labelled rows, dates thinned by train_step.
- explain: per-feature contribution = standardised value x coefficient, logit only.

evaluate.py
- Population: oos rows where screen.passed is True and excess_ret is not NaN. Skip dates with fewer than cfg.min_names rows.
- Scorers: model = prob, momentum = mom_12_1, screen = screen_score, all compared on identical rows.
- IC: Spearman between scorer and excess_ret per date; treat an undefined IC as 0. t-stat = mean/(std(ddof=1)/sqrt(n)); NaN if n < 2 or std is 0. Dates are already non-overlapping, so no further correction.
- AUC: pooled, on per-date percentile ranks of the scorer.
- top_excess: mean excess_ret of the top cfg.top_frac names (at least 1) minus the equal-weight mean of all names that date, averaged over dates. Net subtracts 2 * cost_bps/1e4 * turnover, where turnover is the fraction of names not held on the previous test date (1.0 on the first).
- brier_base: Brier of always predicting the base rate from rows with label_end before the first test date.
- Checks as defined in the contract: enough_dates (n >= min_test_dates), ic_significant (t >= min_tstat), beats_baselines (mean model IC > both baselines), positive_net (model top_excess_net > 0). Any NaN makes its check False. Return plain bools.
- format_report: markdown starting with "SYNTHETIC DATA" when source is synthetic, then a line "VERDICT: NO EDGE" or "VERDICT: EDGE DETECTED (historical, out of sample)", the four checks with values, the summary table, Brier against base, and the trial count if given. End with short caveats: survivorship bias, multiple testing (t >= 2 holds for one predeclared test), simplified costs, not financial advice. For NO EDGE, state that rankings will use the screen only, and that the screen is itself not proven predictive. Do not add the tabulate package; format the table by hand.

TESTS
- Splits: for each fold, every train row's label_end is earlier than the first test date by more than embargo calendar positions; train and test are disjoint; consecutive test dates are horizon positions apart, also across folds; bad test_size raises; short history returns [].
- Leakage: corrupting labels and features at or after a fold's first test date does not change that fold's fitted coefficients.
- rank_features: values within (-0.5, 0.5]; no cross-date influence.
- Hand-built evaluate cases: perfect scorer has IC 1; turnover cost is exact; too few dates gives has_edge False; no predictions gives has_edge False without an exception.
- End to end on make_prices: "signal" mode has has_edge True for seeds 0, 1 and 2; "noise" mode has has_edge True for at most 1 of seeds 0 to 9. If either fails, find the cause. Do not change seeds, thresholds or the generator to pass; report the failure instead.
- Shuffled labels: permuting excess_ret/beat within each date on signal data gives has_edge False.
Keep the whole test suite under about 90 seconds; share data with module-scoped fixtures.

ACCEPTANCE: .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest --durations=5
Do not commit. Report results, line counts, the mean IC and t-stat for each seed, and any deviation.
```

---
### Stage 5: News sentiment (sonnet)

```
Work in the repository root. Read CLAUDE.md and docs/CONTRACT.md first; schemas and signatures are binding. Use .venv/bin/python.

GOAL: implement src/stockrec/news.py (max 110 lines) and tests/test_news.py. Touch nothing else.

CONTEXT: free news covers only recent days, so historical sentiment cannot be backtested honestly. Sentiment is a display-only signal. State this in the module docstring, and that snapshots are saved so it could be tested later.

BEHAVIOUR
- fetch_headlines: per ticker, use yfinance Ticker(t).news. Items may be nested (item["content"]["title"], ["pubDate"], ["provider"]["displayName"], ["canonicalUrl"]["url"]) or flat (title, providerPublishTime, publisher, link); support both and tolerate missing or None values. If it fails or is empty, fall back to feedparser on https://feeds.finance.yahoo.com/rss/2.0/headline?s=TICKER&region=US&lang=en-US. One ticker failing logs a warning and never stops the rest. Skip items without a title or date. Dedupe by (ticker, title). No results gives an empty frame with the contract's columns and dtypes.
- score_headlines: VADER compound on the title, analyser created once and cached. Extend its lexicon with about 25 single-word finance terms on VADER's -4 to 4 scale (beats, misses, upgrade, downgrade, bankruptcy, lawsuit, probe, recall, layoffs, buyback, surges, plunges and similar). Set to neutral any everyday finance words VADER treats as emotional; inspect the lexicon for share, shares, gross, vice and similar.
- summarise_sentiment: scores titles itself, keeps rows with asof - news_lookback_days < published <= asof. Treat a tz-naive asof as UTC. A midnight asof means the end of that day. Mean score per ticker; fewer than cfg.min_headlines gives NaN and "insufficient". Labels: >= 0.15 positive, <= -0.15 negative, else neutral.
- save_snapshot: append to CSV with an added UTC `fetched_at`, skip rows whose (ticker, title) is already stored, create parent directories, return the number of new rows.

TESTS (offline, monkeypatched): both yfinance shapes; malformed items; one ticker raising while another succeeds; RSS fallback; empty result dtypes; lexicon effects ("Company beats estimates" > 0, "Company misses estimates, analyst downgrade" < 0, "Company shares outstanding" about 0); window boundaries; insufficient case; snapshot dedupe across two calls. Add one @pytest.mark.network smoke test for fetch_headlines(["AAPL"]).

ACCEPTANCE: .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest
The network test cannot run in this container; say in your report that live fetching is unverified. Do not commit. Report results, line count and any deviation.
```

---
### Stage 6: Recommendation and CLI (sonnet)

```
Work in the repository root. Read CLAUDE.md and docs/CONTRACT.md first, then skim src/stockrec/. Schemas and signatures are binding. Use .venv/bin/python.

GOAL: implement src/stockrec/recommend.py (max 140 lines) and src/stockrec/cli.py (max 90 lines), with tests/test_recommend.py and tests/test_cli.py. Do not change other modules; if one has a bug, report it with a failing example.

recommend.py
- interest_scores: daily returns minus benchmark returns over the last `window` days. interest = highest correlation with any watchlist ticker, clipped to [0,1]; similar_to = that ticker, or "" if interest is 0. Watchlist names get interest 1 and similar_to "". Ignore watchlist tickers absent from prices. Empty watchlist gives 0 and "".
- rank_candidates: signal = percentile rank among passed names of prob if given, else screen_score. final_score per contract. Break ties by ticker. Screened-out names stay in the table with NA rank, so the user can see why a watchlist name was excluded. Sentiment columns are joined for display and must not affect rank or final_score.
- reasons, plain words, at most 5 items:
  - passed and model: up to 3 largest positive contributions, e.g. "model: high volume trend".
  - passed and screen: up to 3 strongest screen components, e.g. "12-1 month momentum in top 10%".
  - similar_to, e.g. "moves like MSFT (corr 0.62)", or "on your watchlist".
  - negative sentiment: "caution: negative recent headlines".
  - not passed: each failed criterion with value, e.g. "failed volatility: 95% > 80%", or "not enough price history".
- run_pipeline: features, labels, screen, predict_oos, evaluate with logit. Only if report.has_edge: fit_final, predict the last calendar date, pass prob and contributions. Otherwise pass neither. This gate has no override flag. If nothing passes the screen, return a table with all ranks NA rather than raising.

cli.py (argparse, commands as in the contract)
- Prices use universe + watchlist, deduped. --synthetic uses make_prices(mode), make_headlines, dataclasses.replace(cfg, benchmark="SYN_MKT") and the first three stocks as the watchlist, with no network access.
- evaluate prints format_report. For real data only, append (UTC time, model, horizon, mean_ic, ic_tstat, has_edge) to artifacts/trials.csv and pass the row count as n_trials.
- recommend prints the SYNTHETIC DATA banner if relevant, as-of date, verdict line, a statement of whether ranking uses the model or the screen only, the top N, then a watchlist section including screened-out names. End with "Research output, not financial advice. This tool does not place trades." Real data: fetch headlines unless --no-news, and save a snapshot. A news failure must not stop the run.
- Expected errors (missing file, missing benchmark): a one-line message on stderr and return 1.

TESTS
- Signal data: signal_source is "model" and prob_beat is populated for passed names.
- Fallback: patch evaluate to return has_edge False on the same data; signal_source is "screen", all prob_beat are NaN, order matches screen_score when interest_weight is 0, and fit_final is never called.
- Changing sentiment changes no rank or final_score.
- Interest: a near-copy of a watchlist stock scores high with the right similar_to; empty and unknown watchlists work.
- Screened-out watchlist name appears with NA rank and a reason. Nothing passing does not raise.
- CLI: evaluate and recommend in both synthetic modes return 0 and print SYNTHETIC DATA; yf.download patched to raise proves no network use; a missing universe file returns 1; synthetic runs do not write trials.csv.

ACCEPTANCE:
  .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest
  .venv/bin/stockrec evaluate --synthetic noise
  .venv/bin/stockrec evaluate --synthetic signal
  .venv/bin/stockrec recommend --synthetic signal --top 5
  .venv/bin/stockrec recommend --synthetic noise --top 5
Do not commit. Report results, line counts, the four command outputs and any deviation.
```

---
### Stage 7: Streamlit app and EDA notebook (sonnet)

```
Work in the repository root. Read CLAUDE.md and docs/CONTRACT.md first, then skim src/stockrec/. Use .venv/bin/python.

GOAL: create app.py (max 120 lines), notebooks/eda.ipynb and tests/test_app.py. Do not modify src/. No calculation that belongs in stockrec may be written in app.py.

app.py
- Sidebar: data source (Synthetic: signal, Synthetic: noise, Real: yfinance), defaulting to Synthetic: noise; watchlist text box (default watchlist.txt for real data, first three stocks for synthetic); interest weight slider 0 to 1; "Include news" checkbox; Run button. Keep the last result in st.session_state.
- Cache price loading and the pipeline with st.cache_data. Real data uses universe.txt plus the watchlist.
- A persistent st.warning "SYNTHETIC DATA: not real companies or prices" for synthetic sources.
- Tab "Recommendations": verdict, and whether ranking uses the model or the screen only; ranked table; watchlist names that failed the screen and why; note that interest is a preference and sentiment does not affect ranking.
- Tab "Does the model work?": the four checks, the summary table, and a cumulative mean IC line chart by date for model, momentum and screen.
- Tab "Stock detail": pick a ticker; price chart, reasons, headlines with links if available.
- Footer: not financial advice; does not place trades. Show load failures with st.error, not a traceback. Use Streamlit's built-in charts.

notebooks/eda.ipynb
- About 12 to 15 cells, markdown before each code cell. A SOURCE variable at the top defaults to "noise"; "signal" and "yfinance" also work.
- Sections: data quality (missing bars, date ranges); return distribution and fat tails; feature correlations (which are redundant); label base rate over time; per-date IC of each feature, with a note that testing 11 features means some look good by chance; why overlapping labels inflate significance (compare the t-stat from daily dates with that from dates 21 days apart); the walk-forward verdict; a closing "What did we learn?" cell with questions for the user to answer.
- Import from stockrec; do not reimplement features. Use matplotlib. Print SYNTHETIC DATA when relevant. Commit with outputs stripped.

tests/test_app.py: with streamlit.testing.v1.AppTest, run the app, click Run for both synthetic modes, and assert no exception and that the synthetic warning is visible.

ACCEPTANCE:
  .venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest
  Execute the notebook in memory with nbclient for SOURCE "noise" and "signal" without saving outputs.
  Start `.venv/bin/streamlit run app.py --server.headless true` in the background, confirm /_stcore/health returns ok, then stop that process.
Do not commit. Report results, line counts and any deviation.
```

---
### Stage 8: README (haiku)

```
Work in the repository root. Read CLAUDE.md, docs/CONTRACT.md and src/stockrec/. Use .venv/bin/python.

GOAL: write README.md, max 130 lines. Touch nothing else. State only what the code does; do not claim any result on real data, because none has been run.

SECTIONS
1. What it is, in 3 sentences: screens stocks, tests whether a classifier has any predictive edge, and ranks names related to your watchlist. It never trades.
2. Quick start: install, both synthetic demos, tests, the Streamlit app, then real data. Tell the user to edit watchlist.txt and universe.txt.
3. How it works: a short text diagram and one line per module.
4. How the model is judged: label, walk-forward with purge and embargo, non-overlapping test dates, baselines, the four checks, and the screen-only fallback.
5. Synthetic check: actual output lines (verdict, mean IC, t-stat) from running `stockrec evaluate --synthetic noise` and `--synthetic signal`, labelled synthetic, with the exact commands. Copy numbers from the run; do not invent any.
6. Limitations: survivorship bias, multiple testing and trials.csv, simplified costs, yfinance being unofficial with restated prices, short news history so sentiment is display-only, no fundamentals because free ones are not point in time.
7. Ideas for later: FinBERT, point-in-time fundamentals and universe membership, sentiment as a feature once enough snapshots exist.
8. Disclaimer: not financial advice.
Plain language, no badges, no emojis, no marketing words.

ACCEPTANCE: run every offline command in the README and confirm it works; run .venv/bin/ruff check . && .venv/bin/pytest. Do not commit. Report results and any mismatch you found between docs and code.
```

## 4. Risks to check in final review

1. **Leakage.** Search for `shift(-`, `bfill`, `center=True` and any full-sample scaling or ranking. Only `make_labels` may look forward. Confirm the truncation and corruption tests call the real functions.
2. **Purge off by one.** Check the last train `label_end` against the first test date by hand on one fold.
3. **Null tampering.** Confirm seeds 0 to 9, the thresholds and the generator constants match the plan. An agent may have adjusted them to get a pass.
4. **Gate bypass.** With no edge, `prob_beat` must be NaN everywhere in the CLI and the app, and nothing should hint at a model view.
5. **Population mismatch.** Model and baselines must be scored on identical screened rows, the same kind the recommender ranks.
6. **NaN handling.** NaN labels must not become 0, NaN checks must not pass, and stacking must not drop grid rows (behaviour differs across pandas versions).
7. **Live data is unverified.** The container cannot reach Yahoo. On the user's machine, run `pytest -m network`, `stockrec evaluate` and `stockrec recommend`. The yfinance column layout and news format are the likeliest breakages.
8. **Interest and sentiment.** Neither may be presented as predictive, and sentiment must not affect rank.
9. **Survivorship.** If real data shows an edge, treat it sceptically: the universe was picked today, and a hand-picked watchlist adds more hindsight.
10. **Bloat.** Check line counts, unused helpers and extra files against the contract.

# Second round: risk classifier

## 2. Prompts

### Stage A: risk core (sonnet)
```
Repo: the repository root (package stockrec). Read CLAUDE.md and docs/CONTRACT.md first; the contract already describes the risk classifier and is binding. Then read src/stockrec/*.py and tests/.

GOAL: a RISK classifier: will a stock be among the most volatile 20% over the next 21 trading days? Small code; reuse the existing splits, model and t-stat.

HARD RULES
- Never read or evaluate real data in data/cache. Use synthetic data and tmp_path only. No network, no commits.
- Do not edit CLAUDE.md, recommend.py, app.py, FEATURES, screen.py, or the has_edge gate.
- Never change seeds, thresholds or generator constants to get a pass. If a stated expectation fails, stop and report the numbers.

BUILD
1. config.py: RISK_FEATURES.
2. features.py:
   - _wide also returns squared log(high/low) on the calendar, 0.0 on forward-filled days. Update its callers.
   - compute_features appends vol_252 and range_21 after dollar_vol_21, with the same "no price, no features" mask.
   - make_labels appends high_vol and dropped after label_end. H = horizon; use rolling(H) then shift(-(H+1)), so the window is t+2..t+1+H and entry is close[t+1]. Rank across non-benchmark tickers. NaN when unobserved, never 0.
3. model.py: add columns/target as in the contract; defaults keep today's behaviour exactly. In predict_oos, skip a fold whose training target has fewer than 2 classes.
4. evaluate.py: only rename _tstat to tstat. It is at its 150-line limit.
5. synthetic.py, mode "risk":
   - Move the AR(1) loop into _ar1(shocks, phi), same arithmetic.
   - Only in risk mode, after s is built and before base_volume is drawn: idio *= exp(0.4 * sum(_ar1(rng.normal(0, 1, n_days), phi) for phi in (0.995, 0.95))).
   - Noise and signal must make no extra draws and stay byte-identical. sha256 of make_prices(mode).to_numpy().tobytes() now starts 1f61de995ff8b671 (noise) and 8f217f0dfc369439 (signal). Check this once by hand.
   - Comment why the model can win: volatility has a slow and a fast part, so a mix of windows beats any single window.
6. risk.py, at most 110 lines:
   - RiskReport, predict_risk (predict_oos with RISK_FEATURES and "high_vol"), evaluate_risk, format_risk, current_risk; constant MIN_DROP_RATIO = 1.5.
   - Flag rule: per-date rank(pct=True) > 1 - cfg.top_frac. Constant scores flag nobody; the resulting NaN rates must fail the gate, not crash. Checks are plain bools. An empty oos gives n_test_dates 0, not reliable, no exception.
   - current_risk uses calendar[-1]. If reliable: fit_final probabilities and their top 20%. Otherwise risk_prob is NaN and flags come from vol_63 over the same complete rows. Index is all tickers; risk_flag has dtype "boolean", NA if not scored.
   - format_risk starts with SYNTHETIC DATA for synthetic runs, then "VERDICT: RISK MODEL PASSES (historical, out of sample)" or "VERDICT: RISK MODEL NOT PROVEN; flags use the simple 3-month volatility rule". Then the test date range and plain sentences using the numbers of report.scorer: "Of the stocks flagged, X in 100 were among the most volatile fifth over the next month (chance: Y in 100)." and "A in 100 fell 10% or more below the entry price, against B in 100 of the rest." Then model AUC against each simple rule, the checks with values, the summary table and the trial count. Caveats: today's universe only (survivorship); a risk warning, not a return forecast; not financial advice.
7. cli.py: --target, --from (dest="start"), --to (dest="end"), type=pd.Timestamp; add "risk" to the --synthetic choices.
   - Cut prices at --to straight after loading. No rows left: ValueError. Apply --from to oos dates. Both work for either target. When either is set, print the window after the report.
   - --target risk with --model hgb raises ValueError (the gate is predeclared for logit).
   - trials.csv: read old rows with dtype=str, set a missing target to "return", concat the new row, rewrite. Never append rows with a different column count. The risk gain_tstat logged is the smaller of the two. Synthetic runs still write nothing.

TESTS (extend existing files; add tests/test_risk.py)
- features: update COLUMNS so the truncation and corruption tests cover the new columns. Hand-check range_21 (including a filled gap) and vol_252. FEATURES still has 11 names, and NaN in vol_252/range_21 does not change apply_screen.
- labels: hand-check high_vol and dropped timing. Changing close[t] or any price after t+1+H leaves the label at t unchanged; changing t+1+H can change it. The last H+1 dates are NaN. A missing price gives NaN.
- purge: extend test_future_data_does_not_change_the_fit to high_vol with RISK_FEATURES. Also rebuild features and labels from prices cut before a fold's first test date and get the same fold coefficients.
- synthetic: "risk" passes the schema and OHLC checks (not the dollar-volume line). Pin the last SYN_040 close: noise 69.29405969368302, signal 41.45523525833508 (rel 1e-9).
- risk gate, end to end: mode "risk" is reliable for seeds 0, 1, 2 (prototype: 7 of seeds 0-7 pass). Noise is reliable in at most 1 of seeds 0-9.
- risk unit: hand-made perfect scorer; constant scorer; too few dates; thin dates; drop_rest = 0; changing `dropped` never changes predictions; current_risk in both branches.
- cli: --target risk for all three modes. --to D gives the same output as corrupting every price after D. --from keeps only later test dates and leaves their predictions unchanged. With data.load_prices monkeypatched to synthetic prices (benchmark renamed SPY) in tmp_path, an old-format trials.csv migrates and keeps its values.

ACCEPTANCE (all must pass)
export OMP_NUM_THREADS=1; ls tests/test_*.py | xargs -P4 -n1 .venv/bin/pytest -q
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/stockrec evaluate --target risk --synthetic risk
.venv/bin/stockrec evaluate --target risk --synthetic noise
wc -l src/stockrec/*.py   (budgets in the contract)

REPORT: files changed, line counts, test results, both CLI outputs, any deviation.
```

### Stage B: recommend and app integration (sonnet)
```
Repo: the repository root (package stockrec). Read CLAUDE.md, docs/CONTRACT.md (binding), src/stockrec/{risk,recommend,cli,model}.py, app.py, README.md, tests/test_recommend.py, tests/test_app.py, tests/test_cli.py. Stage A already built risk.py: predict_risk, evaluate_risk, format_risk, current_risk, RiskReport (.reliable, .scorer).

GOAL: show the risk flag as a caution. It is not a return forecast and must never change rank, signal or final_score.

HARD RULES
- Never read or evaluate real data in data/cache, and never run the CLI or app on real data. No network, no commits.
- Do not edit CLAUDE.md, risk.py, the has_edge gate, or any threshold or seed. If risk.py looks wrong, report it.

BUILD
1. recommend.py (at most 160 lines):
   - run_pipeline calls predict_risk, evaluate_risk and current_risk, passes the frame to rank_candidates(risk=...), and stores the report in RunResult.risk.
   - rank_candidates joins risk_prob (float64) and risk_flag ("boolean") for display only. risk=None gives NaN and NA. NA must not be treated as True and must not raise.
   - Add one reason to flagged names, including screened-out names. If risk_prob is present: "caution: likely to be among the most volatile fifth over the next month". Otherwise: "caution: high recent volatility (simple rule)".
   - There can now be 6 reasons, so remove the items[:5] cut; a caution must never be dropped.
2. cli.py recommend (at most 135 lines): add risk_flag to the printed columns, plus one line saying whether flags come from the risk model or the simple volatility rule.
3. app.py (at most 135 lines, display only):
   - Add "Synthetic: risk" to SOURCES; keep the default selection on noise.
   - Show risk_flag in the recommendations table, labelled "risk".
   - In "Does the model work?", add a "Risk check" subheader that renders format_risk(result.risk, ...). Keep the return report separate, so NO EDGE on returns is not confused with the risk result. Keep three tabs.
   - Say near the table that the risk flag does not affect ranking.
4. README.md: a short "Risk check" section with the label, 4 features, gate, fallback, the --target/--from/--to commands, and real synthetic outputs you ran. State plainly that most of the power is volatility persistence and that the model adds only a little over ranking by 3-month volatility. Write "Real-data results: to be added after the holdout run"; invent no numbers. Update the pipeline diagram and file list.

TESTS
- Rank, signal, final_score and row order are identical with risk=None, all flagged and none flagged.
- Synthetic risk mode: the report is reliable, risk_prob is in [0, 1] for scored names, and some names are flagged with the model caution.
- Forced gate failure (monkeypatch recommend.evaluate_risk to return failed checks): risk_prob is all NaN, flags equal the vol_63 top 20%, and the simple-rule caution shows.
- A name with incomplete RISK_FEATURES: NA flag, no caution, no exception.
- A name with six reasons keeps both cautions.
- An existing has_edge case gives the same signal_source and prob_beat as before.
- CLI recommend works for all three synthetic modes. App test: add the risk source, and assert the "Risk check" subheader and SYNTHETIC DATA appear.

ACCEPTANCE (all must pass)
export OMP_NUM_THREADS=1; ls tests/test_*.py | xargs -P4 -n1 .venv/bin/pytest -q
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/stockrec recommend --synthetic risk
.venv/bin/stockrec recommend --synthetic noise
wc -l app.py src/stockrec/*.py   (src total at most 1150)

REPORT: files changed, line counts, test results, CLI output, any deviation.
```

## 3. Review risks
1. **Spending the holdout by accident.** After Stage B, any real `recommend` or app run computes the risk report on 2021+ data. Run `evaluate --target risk --to 2020-12-31`, then `--from 2021-01-01` once, before either.
2. **The live gate includes dev dates.** The app and `recommend` gate on all test dates since 2015. Quote the holdout result separately and don't present the app's figure as untouched.
3. **Off-by-one in the label window.** `rolling(H)` with `shift(-(H+1))` must cover t+2..t+22. One day off either misses the horizon or uses the entry-day return.
4. **Dev numbers may shift slightly.** This plan averages drop rates per date and ranks labels across all observed names. If your prototype pooled rows or ranked only complete ones, small differences from 22.5% and 7.6% are definitional.
5. **Survivorship.** Today's universe leaves out failed companies, so drop rates are probably understated, and names without a full forward window are excluded.
6. **Fallback flags can look validated.** In noise mode the `vol_63` rule still flags names. Check that the report shows its hit rate next to chance and says NOT PROVEN.
