# Where the project can go next

Ideas ranked by how useful and how honest they can be with the data at hand. Descriptions of the past need no test. Anything that forecasts needs its own rules file, written and committed first.

## Built

- **Today page.** Which watchlist names moved unusually for them, new one-year highs and lows, filings due, and headlines for the biggest movers.
- **Valuation page.** What a share is worth under assumptions the viewer sets, and the growth its price implies. Accounts come from Yahoo; banks, insurers, property companies, pipelines and utilities are refused.
- **Daily headline collection**, with the news test rules in `NEWS_TEST.md`.

## Next: descriptions, no forecasts

1. **How many separate bets is the watchlist?** Group names that move together, and count the independent groups. The 70 names hold several index funds, four funds of gold or silver miners, and three Canadian bank holdings or funds, so the real number is far below 70.
2. **How stocks move around earnings.** 21,000 filing dates are already stored. Per stock: the usual size of the move, how often it beat its usual range, and how the last eight went. Size only, not direction.
3. **What each name depends on.** Sensitivity to the market, technology, gold, long bonds, the US dollar in Canadian dollars, and Bitcoin. The watchlist already holds a price series for each.
4. **Returns in Canadian dollars.** Convert US names with the exchange rate, so both kinds can be compared fairly.
5. **Scorecard of saved runs.** `screening.db` has a `performance_since` view. Chart it once a few months of runs exist.

## Later: forecasts that need a predeclared test

6. **When do the models work?** Skill in calm and stormy markets, using results already saved in `modelling.db`. The regimes must be fixed before looking.
7. **Watchlist stocks in the models.** Many names are US stocks outside the universe. Adding them changes the tested inputs, so it needs a new universe, a new test, and new data to judge it.
8. **News tone.** See `NEWS_TEST.md`. Earliest result January 2028.
9. **Ensemble score.** See `ENSEMBLE_PLAN.md`.

## Not worth it now

- Price targets or buy and sell signals: the return model has no trusted edge. The Valuation page is not one: its values follow from chosen assumptions and are untested.
- Intraday data: free sources are short and unreliable.
- Larger language models on headlines: the limit is history, not reading skill.
- Trading or broker links: ruled out by the project.
