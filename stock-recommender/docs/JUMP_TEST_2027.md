# Jump warning: 2027 test plan

Drafted 29 December 2026. It counts as predeclared only if it is committed before the first test date, 8 January 2027.

**On hold: this plan no longer matches the code.** Since 29 December 2026 the app's model learns only from dates before 30 November 2022 (`LONG_HISTORY_TEST.md`), `jump_from` and `jump_to` are gone, and the app's AI-era check scores every new date, 2027 included. Before 8 January 2027, either rewrite this plan for the new model or drop it. If nothing is decided by then, treat it as dropped.

## Why

The 2025-2026 test in `JUMP_TEST.md` was run once and passed. Those dates are used up. This is a second one-time test of the same model on dates that had not happened when this was written.

## What is tested

- Question: will a stock move more than 5%, up or down, in a single day at any close from t+2 to t+6?
- Model: unchanged. Same eight inputs, settings, seed and walk-forward retraining every 63 trading days, as in `JUMP_TEST.md`. Retraining may use 2025-2026 rows, and 2027 rows only once their outcomes are known.
- Rivals: the same four. vol_63; vol_63 x (1 + due5); vol_63 x (1 + 2 due5); max(2.5 daily sigmas, usual earnings move if due).
- Stocks: the 240 names in `universe.txt` and `watchlist.txt` at commit `d2f719c`. Later edits to those files do not change the test.
- Software: scikit-learn 1.10.0, pandas 3.1.2, numpy 2.6.0.

## Dates

- The 2025-2026 result is frozen at its 99 dates, 2 January 2025 to 16 December 2026. `Config.jump_to` stops the app and the command line from scoring later dates.
- For the final run, set `jump_from` to 2027-01-01 and `jump_to` to 2027-12-31, then run `stockrec evaluate --target jump` once with the ticker files from the commit named above.
- 23 and 31 December 2026 are on the weekly grid but belong to neither test.
- The new test has 50 weekly dates, 8 January to 30 December 2027. The last outcome is known at the close of 7 January 2028.
- Exact dates assume the usual exchange holidays. An unscheduled closure may shift them; the window stays 1 January to 31 December 2027.

## Pass mark

All of these are needed:

- At least 45 weekly test dates.
- Weekly AUC gain over EVERY rival with t of at least 3.0, the same mark as before.

Why a full year: if the gains match 2025-2026, the chance of passing is about 97% with 50 weeks but only 52% to 65% with 24. If the true gains are half as large, it is 7% to 28% even with 50 weeks, so a fail would not prove that the gain is zero. These are simulations that treat weeks as independent.

A pass shows that the gain is consistent, not that it is large. The report must also give, with no pass mark:

- How many in 100 of the flagged stocks had a 5% day, for the model and each rival, and for the rest.
- How many of the 240 stocks had no usable prices for part of the year, and why.

## Rules

- Run once, after 7 January 2028. No interim looks at 2027 scores, by command or in the app.
- No changes to the model, inputs, rivals, stocks or pass mark after the first test date. A bug that changes scores is fixed and written down here, with the date and whether any 2027 result had been seen.
- A redesigned model is a new question and needs its own later dates.
- If a stock stops trading, its rows count up to its last observed outcome. Keep `data/cache`, because Yahoo may drop its history.
- Report the result whatever it is. After a fail, the flags use the simple rule vol_63 x (1 + due5).
- If the test cannot be run as written, report it as not completed, not as a pass.

## Result

Not run yet.
