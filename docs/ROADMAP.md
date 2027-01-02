# Next phases

Written 29 December 2026, after v0.2.0. Last updated 1 January 2027, after v0.9.0. `TO_DO.md` lists the open tasks. Each phase is one or more feature branches into `dev`, and ends in a release if it works. Descriptions of the past need no test. Anything that forecasts needs its own rules file, committed before the first run.

| Phase | Question it answers | Status |
|---|---|---|
| 0. Protect the tests | Will the data we need for 2027 exist, and be untouched? | Rules published; headlines being watched |
| 1. Know the watchlist | What do I really hold a view on? | Released in v0.3.0 |
| 2. Better accounts | Are the valuation's figures current and complete? | Released in v0.4.0 |
| 3. Earnings and track record | How do these stocks behave around reports, and how have past rankings done? | Open; rankings are being saved |
| 4. New forecasts | Does anything new beat the simple rules? | Open; the swing strategies are stopped |

## Phase 0: protect the tests

1. **The 2027 test of the 5% day model: kept.** Its rules are rewritten for the current model in `JUMP_TEST_2027.md`, and no command or page can score 2027 dates before the final run in January 2028. The rules were on GitHub on 29 December, ten days before the first test date.
2. **Headline collection: repaired, now being watched.** The 18:00 run of 29 December came two hours late, because the Mac's scheduler started before its time zone was set. The job now checks every hour and collects if that evening's run is still missing. The Today page warns about missed evenings. The runs of 29, 30 and 31 December all arrived.

Done when: headlines have arrived five evenings in a row.

## Phase 1: know the watchlist (released in v0.3.0)

The Watchlist page and a Canadian-dollar switch on Compare. All descriptions, no forecasts. On 28 December 2026, 66 of the 70 names could be measured: they form 33 groups and work like about 9 separate bets. ANT, SPCX, LIME and CATL have under a year of prices.

## Phase 2: better accounts (released in v0.4.0)

The Valuation page now reads Yahoo and the company's SEC filings, shows the source of each figure, and lists where the two differ by over 2%. It starts from the latest four quarters when they are complete, and also values watchlist companies outside the 240 that report in US dollars.

Measured on 29 December 2026:

- 175 of the 240 stocks get a value, up from 161. One is refused for missing figures (D.R. Horton's interest), 7 for an operating loss, and the rest by industry.
- Broadcom uses its year to October 2026.
- For yearly figures, Yahoo and the filings agree within 2% on sales, profit before tax, tax, net income, operating cash and equity at least 99% of the time. They agree on operating profit 59% of the time and on debt 58%, mostly because they define them differently. So the filings add to Yahoo and do not replace it.
- Thirteen of the valued stocks started from an older period, because the newest filing lacks a figure under a label that matches Yahoo. More labels were added on 31 December, which leaves eight: Becton Dickinson, Deere, Dollar Tree, FedEx, General Mills, HPE, Kroger and Oracle. The labels tried for them did not match Yahoo closely enough.

Later, if wanted: separate models for banks and property companies, which are most of the 57 refused by industry.

## Phase 3: earnings and track record

1. **Moves around earnings: built, on the Stock page.** For each stock with at least eight reports: the typical size of the move, how often it beat its usual range, and the last eight. Size only, not direction.
2. **Scorecard of saved rankings.** The app's database already has a `performance_since` view. It needs runs to compare. The app saves one when real prices are opened at a local address, if anything changed; the first was saved on 31 December 2026. Opening it once a week is enough.
3. **When do the models work? Answered:** no clear difference between calm and stormy markets, up to 2017. See `CALM_AND_STORMY.md`.

Done when: the page shows these for every stock with enough reports, and at least 12 weekly rankings are saved before any scorecard is shown.

## Phase 4: new forecasts

Each needs predeclared rules, and "no edge" is a valid end. In order:

1. **A list of past index members, including failed companies.** This comes first. Without it, any test of returns is flattered by survivorship bias. If no free source is good enough, stop here and say so.
2. **Does value predict returns?** Possible only after phase 2, using filing dates so that nothing is known early. SEC data starts around 2009, so there are about 13 years before the AI era. Uses the page's fixed starting assumptions, never ones tuned to past returns.
3. **Ensemble score.** See `ENSEMBLE_PLAN.md`. Its target has to be chosen first.
4. **Three swing strategies: stopped.** Drift after earnings, breakouts and dips, under the rules in `STRATEGY_PLAN.md`. On 2006 to 2017 the plain rules showed no edge, and none of 84 model tries passed every mark. They reopen only once item 1 is done.
5. **2027 test of the 5% day model, and headline tone** (`NEWS_TEST.md`). Both can be run in January 2028 at the earliest.

## Price ranges

How far a stock could move in the next week or month, tested on 2006 to 2017 under the rules in `PRICE_RANGES.md`. It passed nine of ten marks, so it is recorded as not proven. The Evidence page shows the test, and the app makes no such forecast.

## Model search

Many tuned models for 5% days, ranked on 2006 to 2017: see `MODEL_SEARCH.md`. After 390 tries the best blend scores 0.8520, against 0.8316 for the app's model. The last gains came from inputs that keep earnings reactions apart from everyday volatility, and from learning from every trading day instead of one in five. 2018 onward stays held out until there is an approach worth checking and Jacob asks. Nothing from it is in the app.

A second search, for high volatility, is in `VOLATILITY_SEARCH.md`. After 129 tries the best blend scores 0.9024, against 0.8873 for the app's model. Logistic regression with six new inputs, which keep earnings reactions apart from everyday volatility, scores 0.8958.

## Night experiments

Unattended work on the 5% day and volatility models follows `NIGHT_RULES.md`: a fixed list of experiments, on dates up to 2017 only. It may merge features into `dev`, never into `main`, and never releases. The code is in `night.py` and `night_runs.py`. Fourteen of the fifteen experiments are done: experiment 4 is a candidate, not proven, and the others gave no gain. Its one test on 2018 to 2022 has rules in `MARKET_VOLATILITY_TEST.md` and has not been run. Experiment 8 waits for a daytime change to `make_labels`. The results are in `NIGHT_LOG.md`.

## Decisions for the owner

| Decision | Needed by |
|---|---|
| The ensemble's target | phase 4 |

## Decided

- **Name:** Bounce Back Trading (bbt), described as a Stock Risk & Opportunity Profiler. The package and commands keep the name `stockrec`.
- **Public app:** simulated prices under real tickers, and nothing from Yahoo. Real prices need the app on your own computer.

## Built

- **Visualizations page.** How each kind of model works, and the scores of both model searches.
- **One local database** for rankings and model results, `data/bounce_back.db`.
- **Today page.** Which watchlist names moved unusually for them, new one-year highs and lows, filings due, and headlines for the biggest movers.
- **Valuation page.** What a share is worth under assumptions the viewer sets, and the growth its price implies.
- **Daily headline collection**, with the news test rules in `NEWS_TEST.md`.

## Not worth it now

- Price targets or buy and sell signals: the return model has no trusted edge. The Valuation page is not one: its values follow from chosen assumptions and are untested.
- Adding watchlist stocks to the models: it changes the tested inputs, so it needs a new universe, a new test and new data.
- Intraday data: free sources are short and unreliable.
- Larger language models on headlines: the limit is history, not reading skill.
- Trading or broker links: ruled out by the project.
