# Three swing strategies: results

Rules: `STRATEGY_PLAN.md`. All results are on dates up to 2017. Nothing from 2018 on has been scored.

## Verdict on the plain rules: no edge in any of the three

Strict rules, 2006 to 2017, average per trade. "Random" means buying random stocks on random days, with the same exits.

| Strategy | Trades | Winners | Return after costs | Against the average stock, after costs | The same, before costs | Random, before costs | Better than random by |
|---|---|---|---|---|---|---|---|
| Drift after earnings | 1,198 | 30% | +0.96% | -0.03% | +0.17% | -0.13% | +0.30% (t = 1.1) |
| Breakout | 1,826 | 51% | +1.76% | -0.77% | -0.56% | -0.33% | -0.24% (t = -0.9) |
| Dip | 1,254 | 65% | +0.39% | -0.33% | -0.13% | -0.09% | -0.04% (t = -0.4) |

- **The returns are positive because stocks on this list rose.** It holds only companies that survived. Holding the average stock over the same days paid as much or more.
- **Stops and targets cost something even on random trades.** So the last column is the fair test of the entry rules, and none of the three can be told from luck.
- **Drift is the only one above random**, but not reliably.
- **Dips win most often and still do not pay:** the average win is 3.0% and the average loss 4.5%. This is also the strategy that the missing failed companies flatter most.
- **Breakouts lose to the average stock** in 9 of 12 years.

For a model, results spread by about 9 points per trade for drift, 8 for breakouts and 3.5 for dips. The kept half has to do better by about twice the spread divided by the square root of the number of trades to stand out from luck: 0.5 points for drift, 0.4 for breakouts and 0.2 for dips.

## Can a model pick the better trades? Not well enough

28 models were tried on each strategy: logistic and ridge regression, boosted trees and random forests. Each learned yearly from earlier trades only. **None of the 84 tries passes all four marks of the plan.** All are in `strategy_tries.csv`.

The try with the highest t for each strategy. Results are per trade, after costs, against the average stock:

| Strategy | Model | Kept | All trades | Kept trades | At 0.25% each way | Gain | t over all | t over calm half | t over strong half |
|---|---|---|---|---|---|---|---|---|---|
| Drift | `boosted-8x200-result-all` | 592 of 1,016 | -0.11% | +0.45% | +0.14% | +0.56% | 2.6 | 1.6 | 1.6 |
| Breakout | `boosted-4x100-result-all` | 1,266 of 1,826 | -0.77% | -0.38% | -0.69% | +0.38% | 2.8 | 2.2 | 2.0 |
| Dip | `forest-100-beat-all` | 669 of 1,254 | -0.33% | +0.01% | -0.29% | +0.34% | 3.9 | 3.0 | 2.1 |

How many of the 28 meet each mark:

| Strategy | Keeps 30 to 70%, and 300 trades | Kept trades beat the average stock | Gain in both halves, and without any year | t of at least 2 over all trades and both filters |
|---|---|---|---|---|
| Drift | 22 | 12 | 16 | 0 |
| Breakout | 13 | 0 | 10 | 1 |
| Dip | 26 | 0 | 26 | 1 |

- **Drift comes closest.** Twelve models keep trades that beat the average stock even at the higher cost. But the lead over the two simple filters is never clear: the highest t is 1.8.
- **Dips are the easiest to sort.** All 28 models gain. They only turn a losing strategy into one that breaks even, and the higher cost makes it lose again.
- **Breakouts still lose** after every model's choice.
- **The best of 28 tries looks better than it is.** The models also share data, so many gains above zero are not many separate signs.
- The missing failed companies flatter all of this, dips the most.

A network was not tried, because the plan allows one only if the simpler models find something. The best try of each strategy was computed again with a separately written loop, and gave the same trades kept and the same results. For dips, the plan's input "whether a report caused it" is covered by the days since the last report, which only the `all` group has.

## How it was run and checked

- On 30 December 2026, with `stockrec strategy NAME`. The rules of each strategy were committed before its first run and have not changed since.
- **One correction after the first runs.** The average stock was compounded day by day, as if rebalanced daily. The plan says its return over the same days, so it is now bought once and held. This moved every strict result by 0.02 points or less, and no verdict. The first figures were -0.05% for drift, -0.79% for breakouts and -0.34% for dips.
- **Random trades held for 8 days without a stop** averaged +0.01% against the average stock before costs, over five draws. So the comparison is fair.
- **When a day touches both the stop and a target, the stop counts.** On random trades with close stops and targets, this caution explains about half of what the exits cost.
- The random column is the mean of eight draws of 20,000 buying signals. Its stops are as far away as the strategy's own.

## Drift after earnings

### Strict rules

| Period | Trades | Against the average stock | t | Return | Winners | Average win | Average loss | Worst 5% | Days held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 1,198 | -0.03% | -0.1 | +0.96% | 30% | +10.54% | -3.21% | -9.33% | 14 |
| Before 2013 | 673 | -0.25% | -0.9 | +0.32% | 28% | +9.98% | -3.45% | -10.17% | 11 |
| From 2013 | 525 | +0.25% | 0.5 | +1.79% | 33% | +11.13% | -2.89% | -8.01% | 21 |
| All, higher cost | 1,198 | -0.33% | -1.2 | +0.66% | 29% | +10.62% | -3.45% | -9.60% | 14 |

| Sold because of | Trades | Return |
| --- | --- | --- |
| average | 511 | +2.76% |
| stop | 622 | -3.28% |
| time | 65 | +27.46% |

| Year | Trades | Against the average stock |
| --- | --- | --- |
| 2006 | 100 | +0.31% |
| 2007 | 82 | +0.56% |
| 2008 | 111 | -0.26% |
| 2009 | 102 | -0.71% |
| 2010 | 81 | -1.11% |
| 2011 | 98 | -0.64% |
| 2012 | 99 | +0.10% |
| 2013 | 113 | +0.40% |
| 2014 | 92 | -0.64% |
| 2015 | 112 | +0.13% |
| 2016 | 104 | +1.62% |
| 2017 | 104 | -0.38% |

Extra trades losing half that would erase the result: 0

### Broad set

| Period | Trades | Against the average stock | t | Return | Winners | Average win | Average loss | Worst 5% | Days held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 3,280 | -0.36% | -2.6 | +0.46% | 29% | +9.44% | -3.27% | -11.10% | 11 |
| Before 2013 | 1,920 | -0.42% | -2.5 | -0.11% | 26% | +9.93% | -3.64% | -12.96% | 8 |
| From 2013 | 1,360 | -0.28% | -1.2 | +1.27% | 34% | +8.90% | -2.69% | -7.74% | 16 |
| All, higher cost | 3,280 | -0.66% | -4.8 | +0.16% | 28% | +9.45% | -3.51% | -11.37% | 11 |

| Sold because of | Trades | Return |
| --- | --- | --- |
| average | 1428 | +2.48% |
| stop | 1715 | -3.40% |
| time | 137 | +27.83% |

| Year | Trades | Against the average stock |
| --- | --- | --- |
| 2006 | 238 | -0.52% |
| 2007 | 242 | -0.13% |
| 2008 | 375 | -0.89% |
| 2009 | 326 | -0.37% |
| 2010 | 250 | -0.32% |
| 2011 | 254 | -0.50% |
| 2012 | 235 | +0.04% |
| 2013 | 266 | +0.12% |
| 2014 | 268 | -0.61% |
| 2015 | 303 | -0.11% |
| 2016 | 291 | +0.01% |
| 2017 | 232 | -0.92% |

Extra trades losing half that would erase the result: 0

## Breakout

### Strict rules

| Period | Trades | Against the average stock | t | Return | Winners | Average win | Average loss | Worst 5% | Days held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 1,826 | -0.77% | -2.8 | +1.76% | 51% | +10.07% | -6.92% | -9.45% | 64 |
| Before 2013 | 929 | -0.83% | -2.6 | +1.07% | 47% | +10.42% | -7.06% | -8.73% | 54 |
| From 2013 | 897 | -0.71% | -1.6 | +2.48% | 56% | +9.76% | -6.74% | -10.13% | 64 |
| All, higher cost | 1,826 | -1.07% | -4.0 | +1.46% | 51% | +9.80% | -7.15% | -9.72% | 64 |

| Sold because of | Trades | Return |
| --- | --- | --- |
| average | 153 | +15.56% |
| stop | 735 | -7.89% |
| time | 938 | +7.07% |

| Year | Trades | Against the average stock |
| --- | --- | --- |
| 2006 | 179 | -1.27% |
| 2007 | 160 | +0.16% |
| 2008 | 75 | +0.42% |
| 2009 | 73 | -2.23% |
| 2010 | 144 | -1.34% |
| 2011 | 134 | -0.98% |
| 2012 | 164 | -0.68% |
| 2013 | 200 | -0.75% |
| 2014 | 186 | -1.05% |
| 2015 | 155 | +0.19% |
| 2016 | 189 | -1.65% |
| 2017 | 167 | -0.04% |

Extra trades losing half that would erase the result: 0

### Broad set

| Period | Trades | Against the average stock | t | Return | Winners | Average win | Average loss | Worst 5% | Days held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 5,820 | -0.67% | -3.9 | +1.90% | 53% | +9.76% | -6.90% | -9.35% | 64 |
| Before 2013 | 3,168 | -0.84% | -3.7 | +1.34% | 48% | +10.35% | -7.03% | -9.05% | 56 |
| From 2013 | 2,652 | -0.47% | -1.8 | +2.56% | 58% | +9.18% | -6.71% | -9.70% | 64 |
| All, higher cost | 5,820 | -0.97% | -5.6 | +1.59% | 52% | +9.58% | -7.06% | -9.62% | 64 |

| Sold because of | Trades | Return |
| --- | --- | --- |
| average | 548 | +15.63% |
| stop | 2232 | -7.89% |
| time | 3040 | +6.61% |

| Year | Trades | Against the average stock |
| --- | --- | --- |
| 2006 | 454 | -1.15% |
| 2007 | 442 | +0.20% |
| 2008 | 263 | +0.09% |
| 2009 | 530 | -2.45% |
| 2010 | 497 | -0.99% |
| 2011 | 448 | -0.51% |
| 2012 | 534 | -0.42% |
| 2013 | 609 | -0.24% |
| 2014 | 595 | -0.82% |
| 2015 | 426 | +0.15% |
| 2016 | 555 | -1.17% |
| 2017 | 467 | -0.02% |

Extra trades losing half that would erase the result: 0

## Dip

### Strict rules

| Period | Trades | Against the average stock | t | Return | Winners | Average win | Average loss | Worst 5% | Days held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 1,254 | -0.33% | -3.0 | +0.39% | 65% | +2.97% | -4.45% | -7.94% | 8 |
| Before 2013 | 642 | -0.47% | -2.8 | +0.00% | 61% | +3.07% | -4.71% | -8.53% | 7 |
| From 2013 | 612 | -0.19% | -1.3 | +0.80% | 70% | +2.89% | -4.10% | -7.25% | 8 |
| All, higher cost | 1,254 | -0.63% | -5.7 | +0.09% | 63% | +2.78% | -4.44% | -8.22% | 8 |

| Sold because of | Trades | Return |
| --- | --- | --- |
| stop | 330 | -5.58% |
| target | 924 | +2.52% |

| Year | Trades | Against the average stock |
| --- | --- | --- |
| 2006 | 101 | -0.22% |
| 2007 | 130 | -0.63% |
| 2008 | 38 | -2.03% |
| 2009 | 22 | -0.66% |
| 2010 | 103 | -1.39% |
| 2011 | 119 | +0.01% |
| 2012 | 129 | +0.27% |
| 2013 | 112 | -0.46% |
| 2014 | 170 | -0.44% |
| 2015 | 95 | -0.12% |
| 2016 | 104 | +0.11% |
| 2017 | 131 | +0.07% |

Extra trades losing half that would erase the result: 0

### Broad set

| Period | Trades | Against the average stock | t | Return | Winners | Average win | Average loss | Worst 5% | Days held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 21,180 | -0.38% | -7.9 | +0.13% | 54% | +3.52% | -3.90% | -12.75% | 4 |
| Before 2013 | 13,340 | -0.44% | -6.4 | -0.03% | 50% | +4.11% | -4.21% | -14.08% | 4 |
| From 2013 | 7,840 | -0.28% | -5.0 | +0.41% | 61% | +2.69% | -3.21% | -9.92% | 5 |
| All, higher cost | 21,180 | -0.68% | -14.2 | -0.17% | 52% | +3.33% | -4.02% | -13.02% | 4 |

| Sold because of | Trades | Return |
| --- | --- | --- |
| stop | 8010 | -4.28% |
| target | 13139 | +2.84% |
| time | 31 | -10.19% |

| Year | Trades | Against the average stock |
| --- | --- | --- |
| 2006 | 1391 | -0.37% |
| 2007 | 1842 | -0.38% |
| 2008 | 3592 | -0.62% |
| 2009 | 1204 | -0.40% |
| 2010 | 1578 | -0.49% |
| 2011 | 2097 | -0.19% |
| 2012 | 1636 | -0.42% |
| 2013 | 1060 | -0.17% |
| 2014 | 1431 | -0.27% |
| 2015 | 2191 | -0.35% |
| 2016 | 1981 | -0.26% |
| 2017 | 1177 | -0.32% |

Extra trades losing half that would erase the result: 0
