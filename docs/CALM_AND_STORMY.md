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

Run once, on 31 December 2026, after the rules were committed (`f67fd97`).

**No clear difference.** Neither model ranks stocks clearly better in calm or in stormy markets, and neither gains clearly more over its simple rule.

| Model | Market | Dates | AUC | Gain over the rule | Flagged stocks with the outcome | All stocks with it |
|---|---|---|---|---|---|---|
| 5% day | Calm | 220 | 0.830 | 0.014 | 14% | 5% |
| | Middle | 215 | 0.830 | 0.013 | 22% | 8% |
| | Stormy | 158 | 0.836 | 0.019 | 50% | 25% |
| High volatility | Calm | 62 | 0.900 | 0.018 | 66% | 20% |
| | Middle | 72 | 0.908 | 0.009 | 67% | 20% |
| | Stormy | 111 | 0.924 | 0.012 | 71% | 20% |

| Stormy minus calm | Difference | 99% range | First half | Second half | Clear? |
|---|---|---|---|---|---|
| 5% day, AUC | +0.006 | -0.025 to +0.037 | -0.003 | +0.021 | No |
| 5% day, gain | +0.005 | -0.007 to +0.015 | -0.004 | +0.005 | No |
| High volatility, AUC | +0.025 | +0.004 to +0.044 | -0.007 | +0.026 | No: the halves disagree |
| High volatility, gain | -0.006 | -0.013 to +0.001 | +0.002 | -0.009 | No |

- **Closest to clear:** the high volatility model's AUC is higher in storms and its range leaves out zero, but the first half of the dates points slightly the other way. By the rules, that is not clear.
- **A 5% day flag means less in calm markets.** The ranking is about as good, but 5% days are rarer: 14% of flagged stocks had one in calm markets, against 50% in stormy ones. The flag marks the riskiest fifth of the day, not a fixed chance. The chance shown beside it is the number to read.
- **Check:** averaged over all its dates, the 5% day model's AUC is 0.8316, the same as on the model search's leaderboard.

**Limits:** the stock list holds only companies that exist today. These dates had been studied before, though not split this way. The range depends on a handful of long storms, such as 2008.
