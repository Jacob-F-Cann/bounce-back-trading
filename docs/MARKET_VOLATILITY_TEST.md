# SPY's volatility in the 5% day model: the 2018 to 2022 test

Written 30 December 2026, before the new version was scored on any date after 2017. Brought up to date that evening, still before any such score, when the other experiments had finished; nothing about the test changed. The rules count as predeclared only if they are on GitHub before the run.

## Why

Night experiment 4 passed every mark on 2013 to 2017, so it is a candidate. `NIGHT_RULES.md` allows a candidate one test on 2018 to November 2022, by day, when Jacob asks.

## Question

Does the 5% day model rank stocks better when it also sees how volatile the whole market has been?

## What is tested

- **New version:** `both` in `experiments/e04_market_volatility.py`, exactly as it was run (fingerprint `7f4dec7e3e0a`). It is the current model plus SPY's yearly volatility over 21 and 63 trading days, unranked.
- **Rivals:** the current model, and the four simple rules it had to beat: vol_63; vol_63 x (1 + due5); vol_63 x (1 + 2 due5); max(2.5 daily sigmas, usual earnings move if due).
- **Current model:** as in commit `7deb40e`. If its settings, inputs or stock list change before the run, use the code from that commit.
- **Training:** both models learn walk-forward, only from outcomes known before each test block, with the same rows and the same gap.
- **Data:** the prices already in `data/cache` and the filings in `earnings.csv`. No downloads for this test.
- **Software:** scikit-learn 1.10.0, pandas 3.1.2, numpy 2.6.0.

## Dates

- The model's existing weekly grid: 246 dates, 3 January 2018 to 14 November 2022.
- Prices and filings are cut off after 29 November 2022, before any input, label or score is made. No outcome reaches the AI era.

## Pass mark

All of these are needed, with the same stocks and dates for every model:

- At least 200 test dates.
- AUC gain over the current model of at least 0.005, with t of at least 3.0.
- AUC gain over every simple rule, with t of at least 3.0.
- The gain over the current model stays above zero when any one calendar year is left out, so that no single year, such as 2020, carries the result.

The first three are the marks from the night rules. The fourth is new, because the gain was uneven before: 0.0020 on 2006 to 2012 and 0.0087 on 2013 to 2017.

**What to expect.** If the weekly gains vary as much as they did in 2013 to 2017, the chance of reaching 0.005 is about:

| True gain | Chance |
|---|---|
| 0.0087, as in 2013 to 2017 | 99% |
| Half of that | 34% |
| 0.0020, as in 2006 to 2012 | 3% |
| None | below 1% |

This treats the weeks as independent, so the real chances are less extreme. A fail would not show that the gain is zero.

The report must also give, with no pass mark:

- The gain over the current model in each calendar year.
- How many in 100 of the flagged stocks had a 5% day, for the new version, the current model and each simple rule, and how many of the stocks not flagged.

## What a result means

These dates are not untouched. The current model was scored on them once, and the stock list holds only companies that survived to today. The candidate was also the best of three versions, and the only one of 14 experiments to pass, 10 of them on this question.

- **Pass:** stronger evidence, not proof. The app does not change unless Jacob decides so, and it may not call the new version proven.
- **Fail:** the version is closed. It is not adjusted and tried again on these dates.
- **Either way,** 2018 to 2022 is used up for the 5% day question. No other 5% day candidate can be tested on it. The other 5% day experiments on the list are finished, and none is a candidate.

This test changes nothing in `JUMP_TEST_2027.md`, which tests the current model. Real proof for the new version needs dates that have not happened yet.

## Rules

- Run once, by day, when Jacob asks. No change to the version, rivals, dates or marks after these rules are on GitHub.
- `stockrec experiment` refuses these dates. `stockrec test-candidate --run-once` runs this test, and has been tried on made-up data only. It refuses a second run, another version, and a changed experiment file, model, stock list or software. It saves the result in `MARKET_VOLATILITY_RESULT.md` before showing it.
- An agent working without supervision never runs it.
- A run that crashes before showing any score may be fixed and repeated, and this file says so. A bug found after a score is seen is recorded here, and Jacob decides.
- Report the result whatever it is. If the test cannot be run as written, report it as not completed, not as a pass.

## Result

Not run yet.
