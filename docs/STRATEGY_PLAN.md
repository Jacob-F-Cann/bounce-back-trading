# Three swing strategies: plan and test rules

Written 30 December 2026, before any result of these strategies was calculated. Setups were counted, to check that there are enough; what happened after them was not looked at. Results are in `STRATEGY_RESULTS.md`. Steps 1 to 5 are done: the plain rules and the models have been run.

## Question

Three rule-based strategies find setups: a jump after earnings, a breakout, and a dip in a rising stock. **Can a model tell the better setups from the worse ones?** The rules find the trade. The model only decides which trades to skip.

This is research on past prices. It places no orders and gives no advice.

## What to expect

The project predicts the size of moves well (AUC 0.83 to 0.85) and their direction barely (0.508). So "no gain" is a likely and valid result. The hope is that a narrow, well-defined setup is easier to judge than every stock on every day.

## Dates

The same as in `MODEL_SEARCH.md`.

| Dates | Use |
|---|---|
| Up to 2005, and to 2007 for drift | Learning only |
| 2006 to 2017, and 2008 to 2017 for drift | Validation: scored as often as needed |
| 2018 to November 2022 | Held out until Jacob asks |
| 30 November 2022 to December 2026 | Never used for choosing |
| 2027 | Sealed for `JUMP_TEST_2027.md` |

Drift starts later because its filing dates begin in August 2004. Prices and filings after 2017 are cut off before anything is calculated. A trade still open at the end of 2017 is left out.

## The strategies

All use the 240 stocks of `universe.txt` that trade at least $10 million a day (21-day average). Each strategy has two sets of setups:

- **Strict:** the written rules. This is what is scored.
- **Broad:** looser rules around them. The model learns from these, so it sees more examples and can find out whether a rule matters.

Every condition is known at the close of day t. The trade is bought at the next day's open.

### 1. Drift after earnings (first)

| Part | Rule |
|---|---|
| Jump | On the filing day or the next: opens above the previous day's high, closes up at least 4%, on at least 1.5 times the usual volume (50-day average) |
| Buy | After the first day, within five, that closes lower or stays inside the previous day's range. Dropped if a close falls below the jump day's low first |
| Stop | The jump day's low |
| Sell | After a close below the 50-day average, once the price has closed above it |
| Longest hold | 84 trading days |
| Broad set | Any rise of at least 2% on the filing day or the next |

**Differs from the original idea:** no earnings or sales surprise against estimates, and no guidance. Free history of what analysts expected at the time was not found. The size of the price jump stands in for the surprise.

### 2. Breakout

| Part | Rule |
|---|---|
| Base | The last 25 days stayed within 15% from high to low |
| Strength | The 126-day return is in the top third of the stocks |
| Buy | After a close above the highest price of the last 63 days, on at least 1.5 times the usual volume |
| Stop | 7.5% below the buying price |
| Sell | One third at a gain of 17.5%; the rest after a close below the 21-day EMA |
| Longest hold | 63 trading days |
| Broad set | Any close above the 63-day high, from a base within 25% |

Cup-and-handle shapes are left out: they have no agreed definition, and trying many would be a hidden search. The base's depth, length and shape are inputs instead.

### 3. Dip in a rising stock

| Part | Rule |
|---|---|
| Trend | Closes above the 200-day average |
| Oversold | 14-day RSI below 35 |
| Support | Closes no more than 3% above the lowest price of days 6 to 63 before |
| Buy | At the next open |
| Stop | 4% below that support |
| Sell | At the 20-day average of the day before |
| Longest hold | 30 trading days |
| Broad set | Any RSI below 40, in any trend |

**Differs from the original idea:** no check of company quality at first. It can only use accounts as they were filed at the time, which start around 2009. It is step 6 below.

## Is there enough history?

Setups from 2006 to 2017. For breakouts and dips, another in the same stock within 21 trading days is not counted.

| Strategy | Strict | 2006 to 2012 | 2013 to 2017 | Months with one | Broad |
|---|---|---|---|---|---|
| Drift | 1,289 | 724 | 565 | 141 of 144 | 3,598 |
| Breakout | 2,341 | 1,105 | 1,236 | 138 of 144 | 9,571 |
| Dip | 1,204 | 606 | 598 | 118 of 144 | 11,520 |

This is enough for simple models, not for networks that read chart shapes. If trade results spread by about 12 points, a gain has to be about 0.7 points per trade to stand out from luck with 1,200 trades. More is needed in practice, because setups come in groups: the 10 busiest days hold 5 to 8% of them.

## How a trade is simulated

- Bought at the open after the signal. A drift or dip trade is skipped if that open is already at or below its stop, and a dip trade if it is at or above its target.
- **Stop:** sold at the stop price, or at the open if the day opens below it.
- **If one day touches both the stop and a target, the stop counts.** Daily prices do not show which came first.
- Exits that need a close (the averages) are sold at the next open. So is a trade at its longest hold.
- Cost: 0.10% each way, as in the rest of the project. Results are also shown at 0.25%.
- One open trade per stock and strategy. The model does not change which trades exist, only which are kept.

**Points settled later on 30 December 2026,** after the drift run and before any result of breakouts or dips:

- A breakout's EMA rule starts only once the third has been sold. Until then only the stop and the longest hold can end the trade. Both parts count in one result, by their share.
- If the day opens at or above a target, it sells at that open, even if the stop is touched later that day. That order is known.
- A dip in the broad set can already be more than 4% below its support. Its stop would be above the price, so it is not bought.
- RSI is Wilder's, the version most charts show. The project's `rsi_14` uses a simple average instead.
- A stock can be bought again as soon as its last trade has ended and a setup is there.

**Result of a trade:** its return after costs, minus the average return of all the stocks over the same days. The comparison is not with SPY: our list holds only companies that survived, so it beats SPY without any skill.

## Step one: do the plain rules work?

Before any model, each strategy is reported on its own:

- Average result per trade, share of winners, average win and loss, the worst 5% of trades, and days held.
- The same by year, and for 2006 to 2012 and 2013 to 2017.
- **How fragile it is:** how many extra trades losing 50% would wipe out the gain. This stands in for the failed companies missing from the list.

The rules above are not adjusted after this report. A strategy that loses still goes on to step two, since a model may find the part that works, but the report says that it lost.

## Step two: can a model pick the better ones?

- **Learning:** walk-forward, refitted at the start of each year on the broad set, only from trades already closed at least five trading days before.
- **Targets:** the trade's result, and whether it beat the average stock.
- **Models:** logistic and ridge regression first, then boosted trees and random forests. A network only if those find something.
- **Inputs:** the 11 of the return model, the 44 of `extra_inputs.py`, and the setup's own:

| Strategy | Inputs of its own |
|---|---|
| Drift | Size of the jump, against the stock's usual report move; share of the gap kept; volume; depth of the pullback; the last four reports' moves |
| Breakout | Depth and length of the base; volume drying up in it; distance above it; where the day closed in its range; distance from the one-year high |
| Dip | RSI; size and speed of the fall; volume; distance from support and from the averages; whether similar stocks fell too; whether a report caused it |

**Score: how much better the kept half does.** Each year the model keeps the strict trades it scores above the middle score of its own training trades. The gain is the average result of the kept trades minus the average of all strict trades, on 2006 to 2017 (2008 for drift). Every try is saved, good or bad.

A model also has to beat two simple filters, so that it is not just rediscovering something obvious: keep the calmer half (lowest 63-day volatility), and keep the half with the strongest past-year return.

## When is one worth checking on held-out dates?

All of these, for one strategy:

- It keeps between 30% and 70% of the trades, and at least 300 of them.
- The kept trades beat the average stock after costs, at 0.25% each way too.
- The gain is above zero in both halves of the dates and with any one year left out.
- The gain over all trades, and over both simple filters, has t of at least 2, counted by month and not by trade.

These marks are only a filter. The best of many tries looks better than it is, so passing is a reason to ask Jacob, not a proof. A test on 2018 to 2022 needs its own rules file with one chosen model, on GitHub before the run. Those dates were already seen by the return model.

## Known weak points

- **Only survivors.** The 240 stocks are today's large companies. This flatters dip buying the most, because dips that ended in failure are missing. It is why drift goes first. **No profit figure from this work may be called trusted until failed companies are included.** Lists of past index members exist; daily prices of the companies that failed are the hard part.
- **Report timing.** Filing dates do not say before or after trading hours, so the jump is looked for on both days. If a company filed days after its press release, its jump is missed.
- **Large companies.** Drift after earnings is thought to be weaker in large, closely watched stocks, which are all we have.
- **Adjusted prices.** Prices are adjusted for dividends and splits, so old price levels differ slightly from those seen at the time.

## Order of work

Each step is its own feature branch into `dev`.

| Step | What | Done when |
|---|---|---|
| 1 | Find drift setups and simulate their trades | Tests cover every exit, gaps through the stop, and that hiding later prices changes no setup |
| 2 | Report on the plain drift rules | Report saved, whatever it says |
| 3 | Models for drift | Every try is in a results file, with the verdict against the marks above |
| 4 | Breakout, steps 1 to 3 | As above |
| 5 | Dip, steps 1 to 3 | As above |
| 6 | Company quality, from accounts as filed at the time | Shown to help or not, on the dips from about 2010 |
| 7 | Prices of failed companies | A usable free source is found, or it is written down that there is none |

Nothing goes in the app until a strategy passes on held-out dates and Jacob decides so.
