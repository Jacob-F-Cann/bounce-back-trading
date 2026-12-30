# Model search

Started 30 December 2026. Jacob asked for many ML approaches, simple and complex, tuned to score well on validation data. This replaces the way of working in `NIGHT_RULES.md`, where each idea had at most three barely tuned versions.

## Dates

| Dates | Use |
|---|---|
| 2006 to 2017 | Validation. Every model is scored here, as often as needed |
| 2018 to November 2022 | Held out. Nothing is scored here until there is an approach worth checking and Jacob asks |
| 30 November 2022 to December 2026 | Never used for choosing a model |
| 2027 | Sealed for `JUMP_TEST_2027.md` |

The one test of experiment 4 in `MARKET_VOLATILITY_TEST.md` is on hold for the same reason.

## How a model is scored

- Question: will a stock move more than 5% in one day next week? One test date a week, as in the app.
- Walk-forward: a model learns only from outcomes known before each test block. Prices and filings after 2017 are cut off before anything is calculated.
- **Score: mean weekly AUC over 2006 to 2017.** Every model scores the same rows. The leaderboard also shows 2006 to 2012 and 2013 to 2017, because a good model should do well in both, and how many in 100 of the top fifth had a 5% day.
- To save time models are refitted once a year in the first pass (`retrain` 252). The best are scored again with the app's schedule, every 63 trading days.
- Every try is saved in `search_results.csv`, good or bad. None is deleted.

## What is searched

- **Models:** logistic regression, splines, boosted trees, random forests, extra trees, neural networks, and averages of the best.
- **Inputs:** `current` (the app's eight), `market` (those and how calm or stormy the whole market is) and `all` (those and every other input of the project).
- **Targets:** 5% day or not, and `level`: how many of the sizes 2, 3, 5, 8 and 12% the largest move passed. The second tells a model more than yes or no.

## What a result means

The best of many tries looks better than it is, so the top score is not a forecast of later accuracy. The stock list also holds only today's survivors. A leader is a reason to look closer, not a better model yet, and it does not enter the app.
