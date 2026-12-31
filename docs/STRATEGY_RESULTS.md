# Three swing strategies: results

Rules: `STRATEGY_PLAN.md`. All results are on dates up to 2017. Nothing from 2018 on has been scored.

## Drift after earnings, plain rules: no edge

Run once on 30 December 2026 with `stockrec drift`. The code was committed before the run, and the rules have not changed since.

- **The strict rules did not beat the average stock:** -0.05% per trade after costs (t = -0.2) over 1,198 trades. Before costs it was +0.15%, less than the 0.20% that a trade costs.
- **The trades did make money, 0.96% each, but so did any stock on this list.** The list holds only companies that survived.
- **The pattern is as designed:** 30% winners, with an average win three times the average loss. A few long winners carry it: the 65 trades still open after 84 days returned 27%.
- **The strict rules did better than the broad set** (-0.05% against -0.38%), so asking for a gap and high volume may help. That was not tested separately.
- **No clear change over time:** -0.27% before 2013, +0.24% from 2013. Neither can be told from zero.

What this means for a model: it has to improve the kept trades by more than about 0.5 points each to stand out from luck, because results spread by 9 points. It also starts from zero, not from a profit.

The simulator was checked with 11,425 random trades held for 21 days: they lost 0.16% against the average stock, close to the 0.20% cost.

### Strict rules

| Period | Trades | Against the average stock | t | Return | Winners | Average win | Average loss | Worst 5% | Days held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 1,198 | -0.05% | -0.2 | +0.96% | 30% | +10.54% | -3.21% | -9.33% | 14 |
| Before 2013 | 673 | -0.27% | -1.0 | +0.32% | 28% | +9.98% | -3.45% | -10.17% | 11 |
| From 2013 | 525 | +0.24% | 0.5 | +1.79% | 33% | +11.13% | -2.89% | -8.01% | 21 |
| All, higher cost | 1,198 | -0.35% | -1.3 | +0.66% | 29% | +10.62% | -3.45% | -9.60% | 14 |

| Sold because of | Trades | Return |
| --- | --- | --- |
| average | 511 | +2.76% |
| stop | 622 | -3.28% |
| time | 65 | +27.46% |

| Year | Trades | Against the average stock |
| --- | --- | --- |
| 2006 | 100 | +0.27% |
| 2007 | 82 | +0.58% |
| 2008 | 111 | -0.29% |
| 2009 | 102 | -0.80% |
| 2010 | 81 | -1.10% |
| 2011 | 98 | -0.66% |
| 2012 | 99 | +0.11% |
| 2013 | 113 | +0.43% |
| 2014 | 92 | -0.66% |
| 2015 | 112 | +0.12% |
| 2016 | 104 | +1.58% |
| 2017 | 104 | -0.38% |

Extra trades losing half that would erase the result: 0

### Broad set

| Period | Trades | Against the average stock | t | Return | Winners | Average win | Average loss | Worst 5% | Days held |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 3,280 | -0.38% | -2.7 | +0.46% | 29% | +9.44% | -3.27% | -11.10% | 11 |
| Before 2013 | 1,920 | -0.44% | -2.7 | -0.11% | 26% | +9.93% | -3.64% | -12.96% | 8 |
| From 2013 | 1,360 | -0.28% | -1.2 | +1.27% | 34% | +8.90% | -2.69% | -7.74% | 16 |
| All, higher cost | 3,280 | -0.68% | -4.9 | +0.16% | 28% | +9.45% | -3.51% | -11.37% | 11 |

| Sold because of | Trades | Return |
| --- | --- | --- |
| average | 1428 | +2.48% |
| stop | 1715 | -3.40% |
| time | 137 | +27.83% |

| Year | Trades | Against the average stock |
| --- | --- | --- |
| 2006 | 238 | -0.55% |
| 2007 | 242 | -0.12% |
| 2008 | 375 | -0.90% |
| 2009 | 326 | -0.48% |
| 2010 | 250 | -0.30% |
| 2011 | 254 | -0.52% |
| 2012 | 235 | +0.05% |
| 2013 | 266 | +0.16% |
| 2014 | 268 | -0.64% |
| 2015 | 303 | -0.12% |
| 2016 | 291 | -0.03% |
| 2017 | 232 | -0.92% |

Extra trades losing half that would erase the result: 0
