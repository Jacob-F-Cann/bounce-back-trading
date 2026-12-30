# News test: rules written before there is data

Draft of 29 December 2026, the day headline collection started. No tone score has been compared with any later price. Change these rules only before the first look at results, and say so here.

## Question

Do stocks with better FinBERT headline tone beat SPY over the next five trading days?

## Data

- Headlines from `data/headlines.csv`, collected from 18:00 New York time each day by `stockrec snapshot-news`. A run that fails or is missed is made up as soon as possible. `data/collections.csv` lists every run.
- A headline counts from its `fetched_at`, never its `published` date. Headlines fetched after 18:30 New York time count from the next trading day.
- The first run fetched stories published before 29 December 2026. They set a starting level only: test dates start in the week of 11 January 2027.
- Only stocks in `universe.txt` as it stands on 29 December 2026.
- A title that appears for more than three stocks is dropped, because it is not about one company.

## Score and outcome

- Score: mean FinBERT tone (positive minus negative) over the last 7 days, for stocks with at least 3 headlines. The model and its revision are fixed in `finbert.py`.
- Outcome: return above SPY from the close after the test date to five trading days later.
- One test date a week, so outcomes do not overlap. Dates with fewer than 100 scored stocks are skipped.

## Rivals

The word-list score, the past 5-day return, and the number of headlines.

## Pass mark

- At least 52 test dates, so the earliest look is January 2028. One look, no earlier peeking.
- Mean rank correlation (IC) above zero with t of at least 3.0.
- Higher mean IC than every rival.
- Still positive after 10 basis points a side.

A t of 3.0 over 52 dates needs a mean IC of roughly 0.04 to 0.06. Smaller effects could be real and still fail. That is accepted: "not proven" is a valid result.

## If it passes

It earns a place as an input to the ensemble plan, not a say in the ranking. If it fails, tone stays display only.
