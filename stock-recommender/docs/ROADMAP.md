# Next phases

Written 29 December 2026, after v0.2.0. Each phase is one or more feature branches into `dev`, and ends in a release if it works. Descriptions of the past need no test. Anything that forecasts needs its own rules file, committed before the first run.

| Phase | Question it answers | Release |
|---|---|---|
| 0. Protect the tests | Will the data we need for 2027 exist, and be untouched? | none; due by 7 January 2027 |
| 1. Know the watchlist | What do I really hold a view on? | v0.3.0, with the Valuation page |
| 2. Better accounts | Are the valuation's figures current and complete? | v0.4.0 |
| 3. Earnings and track record | How do these stocks behave around reports, and how have past rankings done? | v0.5.0 |
| 4. New forecasts | Does anything new beat the simple rules? | v1.0.0, whatever the verdicts |

## Phase 0: protect the tests

1. **Decide on the 2027 test of the 5% day model.** `JUMP_TEST_2027.md` lapses on 8 January 2027, its first test date. Recommended: keep it, rewritten for the model that learns only from dates before 30 November 2022.
   - The app's AI-era check must stop at 31 December 2026, or every visit would peek at the test. That is one new setting, applied wherever AI-era dates are chosen.
   - Rules, model, rivals and pass mark are committed and pushed by 7 January. One run, after 7 January 2028.
   - Why bother: every result so far uses dates that existed when the model was designed. This would be the first that does not.
2. **Make headline collection dependable.** The run set for 18:00 on 29 December did not happen; the cause is not known yet. The news test starts in the week of 11 January and needs regular headlines.
   - Find the cause, then have the app show the last collection date and warn after a missed weekday.
   - Stories that drop out of Yahoo's feed between runs are lost for good.

Done when: the test is committed or formally dropped, and headlines arrive on five weekdays in a row.

## Phase 1: know the watchlist

Of the 70 watchlist names, 55 are outside the 240 stocks and show prices only, so this helps them most. Every price needed is already loaded. One new page, all descriptions, no forecasts.

1. **How many separate bets?** Group names that move together, using the existing correlation code, and count the groups. It holds several index funds and four mining funds, so expect far fewer than 70.
2. **What does each name depend on?** Sensitivity to the market, technology, gold, long bonds, the US dollar in Canadian dollars, and Bitcoin. Show the uncertainty, and give no figure for names with under a year of prices (now ANT, SPCX, LIME and CATL).
3. **Returns in Canadian dollars.** A switch on Compare. The exchange rate goes back to September 2003.

Done when: every name has a group or a stated reason for having none, and the sums are tested on invented data with known answers.

## Phase 2: better accounts

The Valuation page reads Yahoo, which has gaps: 27 stocks are refused for reasons other than industry, 17 of them because figures are missing. Broadcom is valued on its 2025 accounts although it filed 2026 on 16 December.

SEC filings are free, already used for earnings dates, and show when each figure became public. A check of ten companies on 29 December 2026 found:

- Broadcom's complete 2026 year, and interest for Salesforce, which Yahoo lacks.
- Companies label the same item differently. Nike has no operating profit or interest under the usual labels, and Deere's stop in 2024. So the SEC adds to Yahoo and does not replace it.
- 2 to 6 MB a company, about 1 GB for all 240. Fetch one company at a time, or keep a small extract in git as `earnings.csv` does.

Steps:

1. Read SEC accounts, and use the newest complete year from either source. Show which source each figure came from.
2. Compare the two where both exist, and flag differences above 2%, the tolerance used in `Financial-Engine.html`.
3. Use the latest four quarters in place of the last fiscal year.
4. Value watchlist companies outside the 240 that report in US dollars.
5. Later, if wanted: separate models for banks and property companies, which are most of the 52 refused by industry.

Done when: fewer than 10 stocks are refused for missing figures, and Broadcom uses its 2026 accounts.

## Phase 3: earnings and track record

1. **Moves around earnings.** For each of the 239 stocks with filing dates: the usual size of the move, how often it beat its usual range, and the last eight. Size only, not direction.
2. **Scorecard of saved rankings.** `screening.db` already has a `performance_since` view. It needs runs to compare, and none are saved on this computer yet: the app saves one when real prices are opened at a local address. Open it weekly from now on, or schedule it.
3. **When do the models work?** Skill in calm and stormy markets, from results already saved. Define calm and stormy before looking.

Done when: the page shows these for every stock with enough reports, and at least 12 weekly rankings are saved before any scorecard is shown.

## Phase 4: new forecasts

Each needs predeclared rules, and "no edge" is a valid end. In order:

1. **A list of past index members, including failed companies.** This comes first. Without it, any test of returns is flattered by survivorship bias. If no free source is good enough, stop here and say so.
2. **Does value predict returns?** Possible only after phase 2, using filing dates so that nothing is known early. SEC data starts around 2009, so there are about 13 years before the AI era. Uses the page's fixed starting assumptions, never ones tuned to past returns.
3. **Ensemble score.** See `ENSEMBLE_PLAN.md`. Its target has to be chosen first.
4. **2027 test of the 5% day model, and headline tone** (`NEWS_TEST.md`). Both can be run in January 2028 at the earliest.

## Decisions for the owner

| Decision | Needed by |
|---|---|
| Keep or drop the 2027 test | 7 January 2027 |
| Whether the public app should offer real prices, given Yahoo's terms | before sharing it widely |
| A new name for the app | v1.0.0 |
| The ensemble's target | phase 4 |

## Built

- **Today page.** Which watchlist names moved unusually for them, new one-year highs and lows, filings due, and headlines for the biggest movers.
- **Valuation page.** What a share is worth under assumptions the viewer sets, and the growth its price implies.
- **Daily headline collection**, with the news test rules in `NEWS_TEST.md`.

## Not worth it now

- Price targets or buy and sell signals: the return model has no trusted edge. The Valuation page is not one: its values follow from chosen assumptions and are untested.
- Adding watchlist stocks to the models: it changes the tested inputs, so it needs a new universe, a new test and new data.
- Intraday data: free sources are short and unreliable.
- Larger language models on headlines: the limit is history, not reading skill.
- Trading or broker links: ruled out by the project.
