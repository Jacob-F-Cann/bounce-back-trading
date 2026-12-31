# Price ranges

Written 30 December 2026, before any model was scored.

**Question:** how far may a stock's price be from today's in one week (5 trading days) and in one month (21)? The answer is a range that should hold the outcome 80% or 95% of the time. It says nothing about direction.

**Why this one:** the project found no way to tell which stocks beat the market, but the size of moves can be forecast. A range is also easy to check: count how often the outcome landed inside.

## Data

| Group | What it is | Used to train | Used to choose a model |
|---|---|---|---|
| The app's stocks | `universe.txt` | Yes | Yes |
| Other members | Other companies in the S&P 500, 400 and 600 today | In the "wide" runs | No, reported only |
| Former members | Companies that left one of those indexes and still have prices | In the "wide" runs | No, reported only |

- The wider list is in `training_universe.csv`, from Wikipedia's lists of index members and changes on 30 December 2026. A former member counts only if its prices start at least a year before it left, because symbols get reused. A company also needs 400 days of prices by the end of 2017, and $1 million of daily trading on a date to be used on it.
- Left out as bad data: any company with a price of zero or less, or with more than two one-day moves above 100%, up to the end of 2017.
- Companies that failed or were bought mostly have no prices on Yahoo. The wider list makes that problem smaller, not absent.
- Only 2006 to 2017 is scored. Later prices are cut off before anything is calculated, and 2018 onward stays held out until Jacob asks.

## Models

Each forecasts a stock's volatility over the days ahead. The range is that forecast times the multiples that held 80% and 95% of outcomes in the training years.

- `rule`: the app's present typical range. 3-month volatility and a bell curve. Nothing is learned.
- `shape`: 3-month volatility, with the multiples learned.
- `linear`: a regression on recent volatility over several windows, the whole market's, the VIX and expected earnings reports.
- `boosted`: boosted trees on the same inputs.
- `network`: a small neural network on the same inputs.
- `average`: the mean of the last three.

The learned models are run twice: trained on the app's stocks, and on the wide list.

## Score

**Quantile loss** of the 2.5, 10, 25, 50, 75, 90 and 97.5% points, in percentage points of return. A range that is too wide or misses too often both cost. Lower is better. Models are refitted once a year on outcomes known before that year.

## Marks to pass

The simplest model within 0.5% of the best loss, averaged over both horizons, is chosen: in the order listed above, and for the same model the one trained on fewer stocks first. It passes if, on the app's stocks and for both horizons:

1. Its loss is lower than the rule's in 2006 to 2012 and in 2013 to 2017.
2. The gain over the rule has a t-statistic of at least 3 across dates whose outcomes do not overlap.
3. Its 80% range held 78 to 82% of outcomes, and its 95% range 93.5 to 96.5%.
4. Its 80% range held 75 to 85% in each third of stocks, from calm to volatile.

A model that fails is reported as such and stays out of the app.

## Result, 31 December 2026

**The chosen model fails.** It is `linear-own`, the regression trained on the app's stocks. It passed all five marks for one week and four of five for one month. The month's gain over the rule is not clear enough: t is 2.5 and the mark is 3. Full numbers: `range_results.csv`.

| App's stocks | Loss, week | t | 80% held | Loss, month | t | 80% held |
|---|---|---|---|---|---|---|
| `rule`, used today | 0.866 | | 81.8% | 1.739 | | 81.4% |
| `linear-own`, chosen | 0.849 | 7.0 | 80.1% | 1.697 | 2.5 | 80.4% |
| `linear-wide` | 0.849 | 7.5 | 80.3% | 1.699 | 3.1 | 80.9% |
| `average-own` | 0.849 | 6.7 | 80.3% | 1.694 | 2.6 | 80.6% |

- **The gain is real for a week but small:** 2.0% less loss, from a range 7% narrower that still holds 80%.
- **The rule's weak spot:** its range is a little too narrow for calm stocks (79.5% held in a week, 77.9% in a month) and too wide for volatile ones (83.9% and 84.5%).
- **Trees and networks added nothing** over a regression. Volatility mostly follows its own recent past, and a regression captures that.
- **1,163 more companies hardly helped the app's stocks.** They made forecasts for other companies up to 0.6% better.
- **`linear-wide` passes all ten marks, but this does not count.** The rules picked the other model, and switching after seeing the scores would make the marks meaningless.
- For former members the month's 80% range held 78.8%, so forecasts are a little too narrow for companies that later left an index.
