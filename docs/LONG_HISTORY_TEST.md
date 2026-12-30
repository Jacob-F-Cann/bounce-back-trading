# Long-history test: rules written before the run

Written 29 December 2026, before any model was scored on these dates.

## What changes

- Prices start on 29 January 1993, the first day of SPY, instead of 2022.
- Models train, and are tested, only on dates whose outcome was known before 30 November 2022, the day ChatGPT was released. Later dates are the "AI era". They never train a model and never count towards a pass. They are scored once, separately, and shown as a caution. Dates in 2027 are not scored: they are sealed for `JUMP_TEST_2027.md`.
- Today's model is therefore trained on rows up to November 2022 only.

## What does not change

- Inputs, model settings, seeds, rivals, test spacing and pass marks are those already in `config.py`. Nothing is tuned on the new dates.
- The 2025-2026 result in `JUMP_TEST.md` stays on record. It was a test of a model trained on 2022 to 2026 data, so it does not describe the new one.

## Which dates count

| Model | Test dates that count | Why |
|---|---|---|
| Beats the market | All walk-forward dates before the AI era | |
| High volatility | The same, except 2015 to 2020 | The model was designed on those years |
| 5% day | The same, starting once 378 trading days of complete inputs exist | Earnings filings (8-K item 2.02) begin in August 2004 |

## Known weaknesses

- Survivorship bias is much worse than before: a company had to survive up to 30 years to be on today's list. In the 1990s only part of the list was trading.
- With more dates, a very small gain can reach the same t. The size of the gain matters as much as the pass.
- 2021 and 2022 were partly seen in an earlier volatility test on 65 stocks.
- A model that stops learning in 2022 may fit today's market less well. The AI-era check shows by how much.

## Result

Run once on 29 December 2026, on prices to 28 December 2026. Each model was scored once on the dates that count and once on the AI era.

| Model | Verdict | Dates that count | Model | Best rival | Smallest t (needed) |
|---|---|---|---|---|---|
| Beats the market | Passes | 339, July 1994 to October 2022 | mean IC 0.023, AUC 0.508 | momentum: IC 0.014 | 2.23 (2.0) |
| High volatility | Passes | 267, July 1994 to October 2022, without 2015 to 2020 | AUC 0.912 | 1-year volatility: 0.902 | 12.39 (2.0) |
| 5% day | Passes | 837, March 2006 to November 2022 | AUC 0.829 | volatility x (1 + due5): 0.814 | 11.80 (3.0) |

How big the gains are, per 100 flagged stocks:

- 5% day: 28 had one, against 27 with the best simple rule and 7 of the stocks not flagged.
- High volatility: 69 were in the most volatile fifth, against 67 with the best simple rule. 33 fell 10% or more, against 13 of the stocks not flagged.

### AI era, a caution only

| Model | Dates | Result |
|---|---|---|
| Beats the market | 48 | Would not pass: mean IC 0.061, t = 1.97 |
| High volatility | 48 | AUC 0.895, against 0.889 for 1-year volatility |
| 5% day | 203 | AUC 0.840, against 0.827 for the best simple rule |

The 5% day model gives AI stocks chances that are too low. `ai_group.txt` was picked with hindsight, so read this as a warning about its chances, not as a finding about AI stocks.

| Kind of stock | Stock-weeks | Model said | Happened |
|---|---|---|---|
| Frothy, in the AI group | 3,060 | 28% | 36% |
| Frothy, not in the AI group | 3,996 | 13% | 12% |
| Not frothy, in the AI group | 5,344 | 22% | 30% |
| Neither | 35,889 | 9% | 8% |

### The return model passed but is not used

This was decided after seeing the result, so it is a judgement and not part of the rules above. `Config.trust_return_model` is False, and the ranking uses the screen as before. The gate and its verdict are unchanged. Reasons:

- The pass is narrow (t = 2.23 against 2.0), and AUC 0.508 is close to guessing.
- Its largest weight favours volatile stocks. On this list the most volatile fifth beat SPY by 1.5% a month on average and the calmest fifth by 0.2%. Today's list holds only survivors, and risky survivors are the ones that did well, so much of that gap may not have been available at the time.
- It did not reach the mark in the AI era.

A list of each past date's members, with the failed companies, would settle it.
