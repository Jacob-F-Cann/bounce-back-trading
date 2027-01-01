# 5% day model: the sealed 2027 test

Rewritten 29 December 2026 for the current model. The rules count as predeclared only if they are on GitHub before the first test date, 8 January 2027. The first draft, for the earlier model, is in the git history.

## Why

Every result so far uses dates that already existed when the model was designed. This test uses dates that had not happened when its rules were written.

## Question

Will a stock move more than 5%, up or down, in a single day at any close from t+2 to t+6? Does the model say so better than simple rules?

## What is tested

- **Model:** the one the app uses. It learns only from outcomes known before 30 November 2022 and never retrains on later dates. Inputs, settings and seed are in `config.py` and `jump.py`.
- **Row order:** rows are sorted by date, then ticker. The model sets aside a tenth of its training rows by position to decide when to stop learning, so the order matters. Fixed on 31 December 2026: the order could change when later dates were hidden. No score changed on the full price history, which the app and this test use.
- **Rivals:** vol_63; vol_63 x (1 + due5); vol_63 x (1 + 2 due5); max(2.5 daily sigmas, usual earnings move if due).
- **Stocks:** the 240 names in `universe.txt` when these rules were committed. Later edits do not change the test.
- **Software:** scikit-learn 1.10.0, pandas 3.1.2, numpy 2.6.0.

## Dates

- One date a week on the model's existing grid: 50 dates, 8 January to 30 December 2027. The last outcome is known at the close of 7 January 2028. An unscheduled market closure may shift them.
- 23 and 31 December 2026 belong to no test, because their outcomes reach into 2027.

## The seal

- `Config.sealed` stops all scoring of 2027 dates, by every command and page, for all three models. The app's AI-era check ends in December 2026.
- `stockrec evaluate --target jump --era sealed` is the only way to score them. It refuses until every outcome is known.
- The app still shows each day's chances and warnings, and anyone can see what prices then do. Nobody may add these up into a result before the run.

## Pass mark

All of these are needed:

- At least 45 test dates.
- Weekly AUC gain over EVERY rival with t of at least 3.0, the same mark as before.

**Expect a real chance of failing.** From December 2022 to December 2026 the gain over the best rival was 0.013 in AUC. If it stays that size, the chance of passing is about 60%. If it halves, about 8%. If there is no gain, close to zero. These come from resampling those 203 weeks, singly and in runs of eight. So a fail would not show that the gain is zero.

A pass shows that the gain is consistent, not that it is large. The report must also give, with no pass mark:

- How many in 100 of the flagged stocks had a 5% day, for the model, each rival and the stocks not flagged.
- How many of the 240 stocks had no usable prices for part of the year, and why.

## Rules

- Run once, after the close of 7 January 2028, with `universe.txt` and the code from the commit that holds these rules. Update prices and `earnings.csv` first. Every run is logged in `artifacts/trials.csv`.
- No changes to the model, inputs, rivals, stocks or pass mark from 8 January 2027. A bug that changes scores is fixed and written down here, with the date.
- A redesigned model is a new question and needs its own later dates.
- Yahoo restates past prices after dividends and splits, which slightly changes what the model learns. Between 29 and 31 December 2026 this moved single chances by up to 0.19, half of them by less than 0.005, and the average AUC on 2006 to 2017 by 0.0002. So another run on newer prices will not match exactly. The one run counts, and its prices are kept.
- If a stock stops trading, its rows count up to its last observed outcome. Keep `data/cache`, because Yahoo may drop its history.
- Report the result whatever it is. After a fail, the app says so and its flags use the simple rule vol_63 x (1 + due5).
- If the test cannot be run as written, report it as not completed, not as a pass.

## Result

Not run yet.
