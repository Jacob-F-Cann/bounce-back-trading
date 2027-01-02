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
- **Inputs:** `current` (the app's eight), `market` (those and how calm or stormy the whole market is) and `all` (those and every other input of the project). Groups of new inputs can be added to any of them, as in `all+timing+peers`.
- **Targets:** 5% day or not, and `level`: how many of the sizes 2, 3, 5, 8 and 12% the largest move passed. The second tells a model more than yes or no.

## What a result means

The best of many tries looks better than it is, so the top score is not a forecast of later accuracy. The stock list also holds only today's survivors. A leader is a reason to look closer, not a better model yet, and the app does not use it. The Visualizations page shows the scores, with that warning.

## First results, 30 December 2026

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

## Results with new inputs, 30 December 2026

81 more tries, 282 in all. `extra_inputs.py` adds 39 inputs in nine groups. All use only what was known at each close. A stock's peers are the ten that moved most like it over the past year, because today's sector labels were not known then.

What each group adds to the best boosted trees of round one, refitted once a year (0.8404 before):

| Group | Added alone | Lost when left out of all nine |
|---|---|---|
| `timing`: days until the next expected report and since the last | +0.0042 | 0.0043 |
| `peers`: what similar stocks have been doing | +0.0016 | 0.0009 |
| `gaps`: overnight gaps and the recent daily range | +0.0011 | -0.0001 |
| `reports`: reactions to past reports | +0.0009 | 0.0001 |
| `crowd`: how closely all stocks move together | +0.0005 | -0.0006 |
| `sizes`: volatility as a size, not a rank | +0.0005 | -0.0007 |
| `moves`: how often and how lately the stock had 5% days | +0.0003 | -0.0001 |
| `spy`: how calm or stormy SPY is | 0.0000 | -0.0005 |
| `volume`: unusual volume | -0.0001 | -0.0004 |

The leaders on the app's schedule, refitted every 63 trading days:

| Model | AUC 2006 to 2017 | 2006 to 2012 | 2013 to 2017 | 5% days per 100 in the top fifth |
|---|---|---|---|---|
| `r5-blend`: 3 boosted trees, 1 forest, 3 networks | **0.8488** | 0.8450 | 0.8541 | 27.4 |
| `r5-blend-trees`: the same trees and forest alone | 0.8484 | 0.8444 | 0.8540 | 27.3 |
| Best boosted trees, `r5-boosted-27` | 0.8480 | 0.8436 | 0.8540 | 27.2 |
| Best neural network, `r5-network-05` | 0.8459 | 0.8413 | 0.8523 | 27.0 |
| Best forest, `r5-forest-00` | 0.8441 | 0.8410 | 0.8483 | 27.1 |
| The app's settings with the new inputs, `r5-app` | 0.8436 | 0.8406 | 0.8475 | 27.1 |
| Best of the first results, `blend-best` | 0.8420 | 0.8407 | 0.8437 | 27.0 |
| The app's model today | 0.8316 | 0.8326 | 0.8302 | 26.4 |

- **The inputs did most of the work again.** The app's own settings gain 0.0120 of the blend's 0.0172.
- **The next report date matters most.** The app's model only knows whether a report is due within about a week.
- **One set of trees is nearly as good as the blend:** 0.8480 against 0.8488, and far simpler to run and explain.
- The groups, settings and blend members were all chosen on these same dates, so the top scores are somewhat flattering.

## Results with ideas from published strategies, 31 December 2026

69 more tries, 351 in all: rounds six to ten, in `QUANT_IDEAS.md`. `quant_inputs.py` holds the four groups that were kept.

- **The best blend went from 0.8488 to 0.8494** (`r8-blend`, refitted every 63 days). `r10-blend` has 0.8498, a step too small to count under the rules.
- The VIX, trend and a stock's own part of its moves helped a little. The largest move in the same week of past years helped less than the mark, but with all three random seeds.
- Two rounds in a row gave no gain, so the search stopped. More inputs from the same prices should add little.

## One more round: earnings jumps kept apart

Set out on 1 January 2027, before it was scored. This search had stopped after two rounds without a gain. The volatility search then found inputs that were never tried here: past volatility without the reactions to reports, and with the stock's usual reaction added back if a report is due (`VOLATILITY_SEARCH.md`, round 4). Jacob asked to continue, so this idea gets one round.

- Two groups: `expected`, as in that search, looks a month ahead. `week` is the same for the coming week, and counts a report as due if it is expected within three days of it, because the date is an estimate.
- Every member of `r10-blend` gets both groups and keeps its settings. So do the best trees with two more random seeds, and the app's own settings on the app's own inputs.
- All are refitted every 63 days. The mark is `r10-blend`, 0.8498, and 0.8491 for the mean of the best trees' three seeds. A gain under 0.0005 counts as nothing.
- These models already know the days to the next report and the stock's past reactions, so a small gain or none is likely.
- The round is not repeated with other versions, whatever it shows.

### Result, 1 January 2027

11 more tries, 362 in all, refitted every 63 days.

| Model | Before | With both groups | Gain |
|---|---|---|---|
| Blend, `r11-blend` | 0.8498 | **0.8511** | +0.0013 |
| Its three networks | 0.8459 to 0.8471 | 0.8481 to 0.8485 | +0.0014 to +0.0022 |
| Its forest | 0.8452 | 0.8461 | +0.0009 |
| Best trees, mean of three seeds | 0.8491 | 0.8495 | +0.0004 |
| The app's settings and inputs | 0.8316 | 0.8330 | +0.0015 |

- **The blend's gain counts**, and it is the best score of this search so far. It rose in both halves: 0.8467 for 2006 to 2012 and 0.8572 for 2013 to 2017, from 0.8459 and 0.8551.
- **The best trees alone did not gain enough to count.** All three seeds rose, by 0.0001 to 0.0006. Trees could already combine the report date with past reactions. The networks learned it less well, and gained most.
- **The app's model is not clearly better.** Its average rose, but it fell in 2006 to 2012 (0.8326 to 0.8310), and its top fifth caught slightly fewer 5% days: 26.2 per 100 against 26.4.
- **The practical gain is tiny:** the blend's top fifth caught 27.4 per 100, the same as before after rounding.

The same warnings apply: the models were chosen on these dates, and nothing from 2018 on was scored. The round is not repeated.

## Two more rounds: how the models learn

Set out on 1 January 2027, before any of it was scored. Jacob asked for more experiments. So far the search changed inputs and settings. These rounds change how the models learn, with the same prices and inputs.

- **Every day.** All models so far learned from one trading day in five, to save time. Learning from each day gives five times the rows. Their weeks overlap, so the rows repeat much of each other, but a model sees the same move from one day before it and from five.
- **Order.** The score asks only whether the stocks that moved were ranked above the others of the same date. The models learned row by row, so they also had to learn how wild each week was overall. `OrderNetwork` learns from pairs of stocks on the same date instead: the one with the larger move should score higher. Every date counts equally, as in the score.

**Round 12** is refitted yearly to save time. It starts with one model of each kind from `r11-blend`, scored again on the yearly schedule. Each of these three is the mark for its own kind.

- Every day: the three with the same settings, and again adjusted for the extra rows. The trees and forest then need five times the rows in a leaf. The network makes a fifth of the passes, rounded up to two.
- Order: the network with the same settings, and eight new settings drawn at random.

An idea goes on to round 13 if a model gains at least 0.0005 on the mark of its kind. A gain seen only in one of the eight random settings must hold with new random seeds first.

**Round 13** gives each idea that went on to the members of `r11-blend` it suits, refitted every 63 days. The mark is `r11-blend`, 0.8511, and a gain under 0.0005 counts as nothing. If neither idea goes on, round 13 is not run.

### Round 12: every day helps, order does not

18 more tries, 380 in all, refitted yearly.

| Kind | Mark | Every day, same settings | Every day, adjusted | Gain |
|---|---|---|---|---|
| Boosted trees | 0.8486 | 0.8487 | **0.8495** | +0.0009 |
| Forest | 0.8459 | 0.8463 | 0.8468 | +0.0008 |
| Network | 0.8467 | 0.8377 | 0.8477 | +0.0010 |

- **Every day goes on, with the adjusted settings.** All three kinds gained more than the mark, in 2006 to 2012 and by less in 2013 to 2017. The network was slightly worse in the later years: 0.8542 against 0.8546.
- **The network shows why the adjustment matters.** With as many passes as before over five times the rows, it learned its training years too closely and fell to 0.8377.
- **Order does not go on.** The same settings scored 0.8459, and the best of the eight new ones 0.8471, 0.0004 above the mark. Learning row by row costs nothing here.

Round 13 gives every day, with the same adjustment, to all seven members of `r11-blend`. The best trees also get two more random seeds, against 0.8495 for the mean of three before.

### Round 13: the best blend learns from every day

10 more tries, 390 in all, refitted every 63 days.

| Model | Before | Every day | Gain |
|---|---|---|---|
| Blend, `r13-blend` | 0.8511 | **0.8520** | +0.0009 |
| Best trees, mean of three seeds | 0.8495 | 0.8506 | +0.0011 |
| Its two other sets of trees | 0.8493 and 0.8497 | 0.8508 and 0.8503 | +0.0016 and +0.0006 |
| Its forest | 0.8461 | 0.8475 | +0.0014 |
| Its three networks | 0.8481 to 0.8485 | 0.8486 to 0.8493 | +0.0004 to +0.0010 |

- **A gain that counts**, and the best score of this search so far. All nine models improved, and each of the three seeds did.
- **Most of it is in the earlier years.** The blend rose from 0.8467 to 0.8479 in 2006 to 2012, and from 0.8572 to 0.8576 in 2013 to 2017, which alone is under the mark. Two of the three networks fell slightly in the later years. More rows may help most while the history is still short. That was not tested.
- **The practical gain is tiny:** the blend's top fifth caught 27.5 per 100 stocks with a 5% day, against 27.4.
- **It costs time:** five times the rows, and a few hours for nine models on a laptop.

The same warnings apply: the models were chosen on these dates, the stock list holds only today's survivors, and nothing from 2018 on was scored. Nothing is in the app.
