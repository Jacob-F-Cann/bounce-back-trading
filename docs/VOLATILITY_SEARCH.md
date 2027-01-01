# Volatility search

Started 31 December 2026, before any of these models was scored. Jacob asked for more experiments: many ML models, tuned to score well on validation data. The search for 5% days in `MODEL_SEARCH.md` had stopped after two rounds without a gain. The app's other warning, high volatility, had never been searched.

**Question:** will a stock be among the most volatile fifth over the next 21 trading days? The app answers it with logistic regression on four inputs: volatility over 1, 3 and 12 months, and the recent daily range.

## Rules

- The dates of `MODEL_SEARCH.md` apply: every model is scored on 2006 to 2017, as often as needed, and 2018 onward stays held out. Later prices are cut off before anything is calculated.
- **Score: mean AUC over the test dates, one a week.** The app's own test uses one date a month. Weekly dates steady the average, but their months overlap, so they are not separate tests.
- Walk-forward, with outcomes that end at least a week before each test block. Refitted once a year at first. The best are scored again every 63 trading days, as in the app.
- The app's model is scored in the same way, on the same rows. It is the one to beat. Here it learns from the years the search inputs cover, not from 1994 as in the app, so its score is for comparison only.
- **A gain under 0.0005 counts as nothing**, as in the last search.
- At most four rounds. The search stops after two in a row without a gain.
- Every try is saved in `volatility_search_results.csv`, good or bad.

**Targets.** A model may learn the yes or no answer, or something that says more: next month's volatility as a number (`size`), its place among the stocks (`rank`), or how many of the marks 20, 40, 60, 80 and 90% that place passed (`level`). Every model is scored on the yes or no answer.

**Models.** Logistic and ridge regression with and without curves, boosted trees, extra trees, neural networks, and averages of the best. The inputs are those of the last search.

Predicting volatility as a number is the idea of night experiment 8. This search does it without changing `make_labels`.

The best of many tries looks better than it is, and the stock list holds only today's survivors. A leader here is a reason to look closer. The app does not use it.

## Results

### Round 1: five kinds of model

55 tries, refitted yearly. Five were repeats, because the draw gave the linear models the same settings twice and one equals the app's model on more inputs.

| Model | AUC 2006 to 2017 | 2006 to 2012 | 2013 to 2017 | High volatility per 100 in the top fifth |
|---|---|---|---|---|
| Best boosted trees, `v1-boosted-08` | **0.8998** | 0.9089 | 0.8872 | 65.6 |
| Best neural network, `v1-network-02` | 0.8984 | 0.9076 | 0.8856 | 65.1 |
| Best forest, `v1-forest-02` | 0.8964 | 0.9071 | 0.8817 | 65.0 |
| Best linear model, `v1-linear-02` | 0.8951 | 0.9066 | 0.8792 | 64.9 |
| The app's settings with all nine groups, `app-3` | 0.8936 | 0.9055 | 0.8771 | 64.7 |
| The app's model on its four inputs, `app-0` | 0.8871 | 0.9018 | 0.8670 | 64.2 |

- **Every model beat the app's**, and the gain is larger in the later years.
- **The best of every kind used the longest list of inputs.** With the app's own settings, the inputs give 0.0064 of the best model's 0.0126 gain.
- **The best target is not known yet.** The three best models learned yes or no, but all three also had the longest list.

Round 2 takes `v1-boosted-08` and changes one thing at a time: the random seed, the target, each group of inputs left out, and four groups not tried yet. It also draws new settings for trees, forests and networks on the longest list. The mark is 0.8998.
