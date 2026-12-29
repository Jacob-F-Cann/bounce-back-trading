# Long-history test: rules written before the run

Written 29 December 2026, before any model was scored on these dates.

## What changes

- Prices start on 29 January 1993, the first day of SPY, instead of 2022.
- Models train, and are tested, only on dates whose outcome was known before 30 November 2022, the day ChatGPT was released. Later dates are the "AI era". They never train a model and never count towards a pass. They are scored once, separately, and shown as a caution.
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

Not run yet.
