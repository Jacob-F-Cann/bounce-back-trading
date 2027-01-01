# When do the models work? Calm and stormy markets

**Question:** does the 5% day model, or the high volatility model, do better in calm or in stormy markets?

This describes finished tests. It cannot pass or fail a model, and it changes no model, flag or gate.

## Rules, written 31 December 2026 before any score was split

**Calm and stormy.** Take SPY's volatility over the last 63 trading days, and its place among all such values since 1993 up to that day. So each label uses only what was known then.

| Market | SPY's volatility |
|---|---|
| Calm | lowest third of its past |
| Middle | middle third |
| Stormy | highest third |

**Scores.** The saved walk-forward scores of the app's two models (`past_scores/`). Nothing is refitted. The return model is left out, because the app does not use it.

**Dates.** Prices are cut at 31 December 2017 before anything is calculated, so 2018 onward stays held out.

- 5% day model: March 2006 to December 2017, one date a week.
- High volatility model: July 1994 to December 2014, one date a month. 2015 to 2020 never counts, because the model was designed on those years.

**Measures,** each worked out per date and then averaged over the dates of a market:

- **AUC:** how well the model ranks that day's stocks. 0.5 is guessing.
- **Gain:** that AUC minus the AUC of the simple rule the app would use without the model. That is `hand2` for 5% days and `vol_63` for high volatility.
- **Hit rate and base rate:** how often the flagged fifth, and all stocks, had the outcome. For information only, because big moves are more common in storms whatever the model does.

**Comparison.** Stormy minus calm, for AUC and for gain: four comparisons in all. Storms last for months, so dates next to each other are not separate evidence. The range comes from redrawing half-year blocks of dates 2,000 times (26 weekly or 6 monthly dates, seed 0).

A difference is **clear** only if all of these hold:

1. Its 99% range leaves out zero.
2. It has the same sign in the first and second half of the dates.
3. Calm and stormy each have at least 24 dates.

Otherwise the answer is "no clear difference".

**Run:** `stockrec compare-markets`. It writes `market_results.csv`.

## Result

Not run yet.
