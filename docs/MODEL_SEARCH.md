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

## Results so far, 30 December 2026

201 tries: 107 models in round one, 80 neural networks in rounds two and three, and the leaders refitted and averaged. These are the leaders on the app's schedule, refitted every 63 trading days:

| Model | AUC 2006 to 2017 | 2006 to 2012 | 2013 to 2017 | 5% days per 100 in the top fifth |
|---|---|---|---|---|
| `blend-best`: 2 boosted trees, 1 forest, 3 networks | **0.8420** | 0.8407 | 0.8437 | 27.0 |
| `blend-trees`: the same trees and forest alone | 0.8410 | 0.8393 | 0.8433 | 27.1 |
| Best boosted trees, `r1-boosted-03` | 0.8408 | 0.8388 | 0.8437 | 27.0 |
| Best neural network, `r3-network-15` | 0.8398 | 0.8385 | 0.8415 | 26.9 |
| The app's settings with all inputs | 0.8381 | 0.8367 | 0.8401 | 26.9 |
| Best random forest, `r1-forest-07` | 0.8374 | 0.8364 | 0.8388 | 26.9 |
| The app's model today | 0.8316 | 0.8326 | 0.8302 | 26.4 |

- **Inputs helped most.** All inputs with the app's own settings give 0.0065 of the blend's 0.0104 gain.
- **Tuning the neural network took it from 0.7658 to 0.8398.** Wide layers, fast learning and SiLU did best. The best settings then scored within 0.002 of each other, so more tuning of the same inputs should add little.
- **The practical gain is small:** about 0.7 more 5% days per 100 flagged stocks.
- The members of the blends were picked by their scores on these same dates, so the blends look a little better than they are.
