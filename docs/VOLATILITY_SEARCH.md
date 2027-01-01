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

### Round 2: one change at a time

42 tries, refitted yearly. The mark is `v1-boosted-08`, 0.8998.

| Change to the best model | AUC | Gain |
|---|---|---|
| Two other random seeds | 0.8998 and 0.9000 | 0.0000 and +0.0002 |
| Learns volatility as a number (`size`) | 0.8989 | -0.0009 |
| Learns how many marks were passed (`level`) | 0.8987 | -0.0011 |
| Learns the place among the stocks (`rank`) | 0.8981 | -0.0017 |
| Without `timing` | 0.8960 | -0.0038 |
| Without `gaps` | 0.8992 | -0.0006 |
| Without `peers` | 0.8992 | -0.0006 |
| Without any one of the six other groups | 0.8996 to 0.8999 | -0.0002 to +0.0002 |
| With `crowd` | 0.9001 | +0.0003 |
| With `volume`, `spy` or `seasons` | 0.8996 to 0.8999 | -0.0002 to +0.0001 |
| Best new settings, `v2-boosted-02` | **0.9004** | +0.0006 |

- **A small gain by the rule:** 0.00057, just over the 0.0005 mark. It is the best of 12 new settings, so part of it may be luck.
- **Yes or no is the best target.** With the same inputs and settings, the other three were all worse. So the idea of night experiment 8 does not help these trees.
- **The days until the next report matter most**, as they did for 5% days. The app's volatility model does not know them.
- **More tuning did not help the other kinds.** The best new forest has 0.8971, up from 0.8964. The best new network has 0.8980, below round 1's 0.8984.

Round 3 refits the leaders every 63 trading days, as in the app, and averages their ranks. The members were fixed before any average was scored:

| Blend | Members |
|---|---|
| `v3-blend-trees` | `v1-boosted-08`, `v2-boosted-02`, `v2-boosted-04`, `v2-forest-00` |
| `v3-blend` | the same and `v1-network-02`, `v1-network-05`, `v2-network-04` |
| `v3-blend-linear` | the same and `v1-linear-02` |

Each blend is compared with the best single model on the same schedule: 0.9004 for yearly refits. The best model is also refitted with two other random seeds.

### Round 3: blends, and is it luck?

| Model | Refitted yearly | Every 63 days | High volatility per 100 in the top fifth |
|---|---|---|---|
| `v3-blend`: 3 boosted trees, 1 forest, 3 networks | 0.9009 | **0.9014** | 65.6 |
| `v3-blend-linear`: the same and a linear model | 0.9008 | 0.9013 | 65.6 |
| `v3-blend-trees`: the trees and forest alone | 0.9005 | 0.9008 | 65.6 |
| Best single model, `v2-boosted-02` | 0.9004 | 0.9006 | 65.5 |
| Best neural network, `v2-network-04` | 0.8980 | 0.8992 | 65.2 |
| The app's settings with nine groups, `app-3` | 0.8936 | 0.8940 | 64.8 |
| The app's model on its four inputs, `app-0` | 0.8871 | 0.8873 | 64.1 |

The last column is for refits every 63 days.

- **The blend gains 0.0007** over the best single model when refitted every 63 days, which counts. Yearly the gain is 0.0005 (0.00056).
- **Round 2's gain was not one lucky seed.** Two more seeds of its best model scored 0.9003 and 0.9006. Its three seeds average 0.9004, against 0.8999 for the old settings.
- Networks help the blend although each is worse alone. The linear model does not.

Round 4 is the last one. It tries one new group of inputs, `expected`:

- A stock's past volatility includes its jumps on earnings reports. They return next month only if a report falls in it.
- So these inputs take the reactions to reports out of past volatility (1, 3 and 12 months), and add the stock's usual reaction back if its next report is expected within the month.
- Keeping jumps apart follows Andersen, Bollerslev and Diebold, "Roughing It Up", 2007. The expected date is the one in `timing`: about a year after last year's report.

All seven members of `v3-blend` get the group and keep their settings. The mark is 0.9014 for the blend, refitted every 63 days. The best single model is also run yearly with three seeds, against 0.9004 on average. Three logistic regressions show whether the app's simple kind of model gains from these inputs.

### Round 4: reports kept apart from everyday volatility

| Model | Refitted | Before | With `expected` | Gain |
|---|---|---|---|---|
| Blend | every 63 days | 0.9014 | **0.9024** | +0.0011 |
| Best single model, `v2-boosted-02` | every 63 days | 0.9006 | 0.9013 | +0.0006 |
| The same, mean of three seeds | yearly | 0.9004 | 0.9011 | +0.0007 |
| Network `v1-network-02` | every 63 days | 0.8991 | 0.9013 | +0.0021 |
| The app's settings with all nine groups | every 63 days | 0.8940 | 0.8984 | +0.0044 |
| The app's model on its four inputs | every 63 days | 0.8873 | 0.8958 | +0.0084 |

- **A gain that counts.** All seven members of the blend improved, and with each of the three seeds the trees beat every old one.
- **The app's simple model gains most.** Logistic regression on its four inputs and the six new ones gets 0.0084 of the blend's 0.0151 gain over the app's model. The `timing` group alone gives it 0.0042: a linear model cannot combine a date with a stock's usual reaction by itself.

## Conclusion

129 tries in four rounds, the most the rules allow. The last round still gave a gain, so the search ended at its limit, not because ideas ran out.

| Model, refitted every 63 days | AUC 2006 to 2017 | 2006 to 2012 | 2013 to 2017 | High volatility per 100 in the top fifth |
|---|---|---|---|---|
| `v4-blend`: 3 boosted trees, 1 forest, 3 networks | **0.9024** | 0.9117 | 0.8896 | 65.6 |
| Best single model, `v4-from-v2-boosted-02` | 0.9013 | 0.9103 | 0.8888 | 65.5 |
| Logistic regression with `expected`, `v4-app-expected` | 0.8958 | 0.9076 | 0.8794 | 64.9 |
| The app's model on its four inputs, `app-0` | 0.8873 | 0.9021 | 0.8670 | 64.1 |

- **The practical gain is small:** about 1.5 more correct flags per 100 for the blend, and 0.8 for the simple model. The ranking of all stocks improves more than the top fifth does.
- **The most useful finding is the simple one.** Whether a report is due next month, and how the stock usually reacts, is what the app's volatility model misses.
- The models, inputs and blend members were chosen on these same dates, and the stock list holds only today's survivors, so the scores are flattering. Nothing from 2018 on was scored, and the app is unchanged.
