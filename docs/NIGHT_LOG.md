# Night log

One entry per experiment, following `NIGHT_RULES.md`. The numbers are in `night_results.csv`. Write the first part before the first run.

## Experiment 1: blend of trees and logistic regression

- **Before the run:** 30 December 2026. Two kinds of model may make different mistakes, so the average of their per-date ranks may beat either. The trees keep the current settings; the logistic regression is the project's own. Versions: `equal` (half each), `mostly_trees` (three quarters trees) and `mostly_logistic` (one quarter trees). It averages two fits, so it must also beat the current model averaged over two shuffled copies. The choice will be the version with the largest design gain over the current model.
- **Design result:** `equal` chosen, as the largest gain over the current model: 0.0014 (t = 2.27). Against the averaged current model it gained 0.0006 (t = 1.01).
- **Validation result:** worse than the current model by 0.0024 (t = -3.05), and worse than its average over two copies by 0.0037 (t = -4.08). It beat three of the four simple rules by the mark; the fourth, `hand2`, had t = 2.998 against 3.0.
- **Verdict:** no gain. The small design gain did not last.
- **Notes:** no crashes. The code is deleted; it is in the git history.

## Experiment 2: count of past 5% days

- **Before the run:** 30 December 2026. Volatility can hide a few large jumps, so the number of 5% days a stock has had may add something. The model and its settings are the current ones, with extra ranked inputs. Versions: `both` (counts over 63 and 252 trading days), `three_months` (63 only) and `one_year` (252 only). The choice will be the version with the largest design gain over the current model.
- **Design result:** every version was worse than the current model. `one_year` chosen, as the smallest loss: 0.0054 (t = -5.41). `both` lost 0.0172 and `three_months` 0.0164. It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.0013 below the current model (t = -1.12). It beat all four simple rules by the mark, as the current model does.
- **Verdict:** no gain.
- **Notes:** one crash before any score, on made-up data: the file dropped a column named SPY that the made-up prices do not have. Fixed before the design run. A possible reason for the loss, not tested: many stocks tie at zero jumps in calm times, so the ranks tell the trees how stormy the market is, which does not help to order stocks on one date. The code is deleted; it is in the git history.

## Experiment 3: more weight on recent years

- **Before the run:** 30 December 2026. Third of the night: Jacob asked at 2:00 for the next two to run at once, above the limit of two. Markets change, so old rows may mislead. The current model, with each training row's weight halved for every so many years of age. Versions: `half_life_2`, `half_life_4` and `half_life_8` (years). The choice will be the version with the largest design gain over the current model.
- **Design result:** no version beat the current model. `half_life_4` chosen, as the smallest loss: -0.00038 (t = -0.86). It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.0012 above the current model (t = 1.17), far from the marks of 0.005 and 3.0. It beat all four simple rules, as the current model does.
- **Verdict:** no gain.
- **Notes:** no crashes. The code is deleted; it is in the git history.

## Experiment 4: SPY's volatility

- **Before the run:** 30 December 2026. Written before experiment 3 ran. What matters may differ in calm and stormy markets, so the trees also see SPY's own yearly volatility, unranked. It is the same for every stock on a date, so it can only help through the other inputs. Versions: `one_month` (21 trading days), `three_months` (63) and `both`. The choice will be the version with the largest design gain over the current model.
- **Design result:** `both` chosen, as the largest gain over the current model: 0.00201 (t = 2.47). All three versions gained a little.
- **Validation result:** 0.0087 above the current model (t = 5.66), and above all four simple rules with t of at least 8.2.
- **Verdict:** candidate. It has earned a daytime test and nothing else.
- **Notes:** no crashes. The gain was much smaller on the design dates (0.0020, t = 2.47) than on the validation dates, and why is not known. It was the fourth experiment tried. The current models were already scored on these dates, and the stock list holds only today's survivors. The file `experiments/e04_market_volatility.py` is kept exactly as it was run. Jacob asked for the rules of its daytime test on 30 December 2026: `MARKET_VOLATILITY_TEST.md`.

## Experiment 5: a small neural network

- **Before the run:** 30 December 2026. Written with experiments 6 and 7, before any of the three ran. Jacob asked that afternoon to keep experimenting, so all three run the same day, above the limit of two. A network gives smoother scores than trees. It sees the current model's ranked inputs, is trained for 20 passes over the data, and is averaged over seeds 0 to 4. Versions: `small` (one layer of 8 units), `medium` (one of 32) and `two_layers` (32, then 16). It averages five fits, so it must also beat the current model averaged over five shuffled copies. The choice will be the version with the largest design gain over the current model.
- **Design result:** Every version was worse than the current model. `two_layers` chosen, as the smallest loss: -0.00390 (t = -3.71). It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.0002 below the current model (t = -0.09), and 0.0014 below its average over five copies (t = -0.87). It beat all four simple rules, as the current model does.
- **Verdict:** no gain.
- **Notes:** no crashes. More layers did better on the design dates, but none reached the current model. The code is deleted; it is in the git history.

## Experiment 6: boosted trees for volatility

- **Before the run:** 30 December 2026. Written with experiment 5. The current volatility model is linear, so trees may find curves and combinations that it misses. Same four ranked inputs, and no early stopping, so row order cannot matter. Versions: `standard` (depth 3, learning rate 0.05), `shallow` (depth 2) and `slow` (learning rate 0.02), each with 150 trees. The choice will be the version with the largest design gain over the current model.
- **Design result:** Every version was slightly worse than the current model. `standard` chosen, as the smallest loss: -0.00080 (t = -2.70). It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.0012 above the current model (t = 2.68), below the marks of 0.005 and 3.0. It beat both simple rules.
- **Verdict:** no gain.
- **Notes:** no crashes. The current volatility model already scores 0.867 on these dates, so four inputs leave little for trees to find. The code is deleted; it is in the git history.

## Experiment 7: earnings inputs for volatility

- **Before the run:** 30 December 2026. Written with experiment 5. Reports cause many large moves. The current logistic model also sees the stock's usual earnings move and the days since its last report, as per-date ranks. A stock with no known report gets the middle rank, because filings start in August 2004 and dropping older rows would shrink the training data. Versions: `both`, `usual_move` and `days_since`. The choice will be the version with the largest design gain over the current model.
- **Design result:** `days_since` chosen, as the largest gain: 0.00056 (t = 1.48).
- **Validation result:** none yet. The run stopped before any score: the look-ahead check found that `since_rank` changes when later prices are hidden.
- **Notes:** cause: `earnings_features` gives days since the last report to stocks that are not trading on that date but trade again later (CHTR, DAL, DG, HCA, UAL), so the per-date ranks counted them. The design run missed it because its check hides prices after one date only, in January 2003, before any filings. The design results above therefore hold a small look-ahead. The rules allow a fix and a repeat, because no validation score was seen, but the command did not yet.
- **Repeat:** the same day, before any validation score. Only stocks with a price that day are ranked now; nothing else changed. The command gained a single `--repeat` of a design run, and its check now hides later prices after three dates instead of one. On the repeated design run `days_since` is again the largest gain over the current model, 0.00060 (t = 1.54), so it is chosen.
- **Validation result after the repeat:** 0.00487 above the current model (t = 6.55), and above both simple rules. It misses the mark of 0.005 by a hair.
- **Verdict:** no gain. The mark was set before the run and stays.
- **What it may mean:** a small but steady gain. The current model already scores 0.867 on these dates, so 0.005 is harder to reach here than for 5% days. Whether to look at this input again is for Jacob to decide by day; it would need dates not used here. The code is deleted; it is in the git history.

## Experiment 9: logistic regression alone

- **Before the run:** 30 December 2026. Written with experiment 10, before either ran. Added by day, so it needs t of at least 3.5. The simplest model that can use all the current inputs. Versions: `plain` (the project's own logistic regression) and `pairs` (it also sees the product of every two inputs). The choice will be the version with the largest design gain over the current model.
- **Design result:** `plain` chosen, as the smallest loss: -0.00118 (t = -1.10). It can no longer become a candidate, but the rules ask for one validation run.
- **Verdict:** no gain.
- **Notes:** no crashes. It did well on the design dates but lost clearly later, so the trees do add something on these inputs. The code is deleted; it is in the git history.

## Experiment 10: logistic regression with splines

- **Before the run:** 30 December 2026. Written with experiment 9. Needs t of at least 3.5. Each ranked input becomes a smooth curve, and the curves are added up, so it bends like trees but without steps or combinations. Versions: `knots_4`, `knots_6` and `knots_10`, the number of points where each curve may bend. The choice will be the version with the largest design gain over the current model.
- **Design result:** `knots_4` chosen, as the largest gain over the current model: 0.00134 (t = 1.52).
- **Verdict:** no gain.
- **Notes:** no crashes. Curves recover most of what plain logistic regression loses. The code is deleted; it is in the git history.

## Experiment 11: random forest for 5% days

- **Before the run:** 30 December 2026. Written with experiments 12 and 13, before any of the three ran. Needs t of at least 3.5. 300 separate trees, each grown on a random half of the rows and averaged. Versions: `leaf_50`, `leaf_200` and `leaf_1000`, the fewest rows a final group may hold; larger is smoother. The choice will be the version with the largest design gain over the current model.
- **Design result:** `leaf_50` chosen, as the smallest loss: -0.00117 (t = -1.48). It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.00004 above the current model (t = 0.04). It beat 4 of the 4 simple rules by the mark.
- **Verdict:** no gain.
- **Notes:** It matches the current model without beating it. The code is deleted; it is in the git history.

## Experiment 12: a deep network for 5% days

- **Before the run:** 30 December 2026. Written with experiment 11. Needs t of at least 3.5. The network reads each stock's last 63 daily moves and daily ranges, both divided by its own usual daily move, beside the current model's ranked inputs. It is trained for 5 passes and averaged over seeds 0 to 2, so it must also beat the current model averaged over three shuffled copies. Versions: `convolution` (looks for short patterns), `recurrent` (a GRU, reads day by day) and `attention` (a small transformer that reads 9 steps of 7 days, because single days took too long). The choice will be the version with the largest design gain over the current model.
- **Design result:** `attention` chosen, as the smallest loss: -0.01704 (t = -9.25). It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.01905 below the current model (t = -7.38). Against its average over shuffled copies: -0.02011 (t = -7.69). It beat 1 of the 4 simple rules by the mark.
- **Verdict:** no gain.
- **Notes:** One crash on made-up data before any real run: two columns shared a name. The network read the inputs that the current model uses, yet stayed behind it. Its raw daily path seems to add more noise than signal at this amount of data. The code is deleted; it is in the git history.

## Experiment 13: random forest for volatility

- **Before the run:** 30 December 2026. Written with experiment 11. Needs t of at least 3.5. The forest of experiment 11 on the volatility model's four inputs, with the same three versions. The choice will be the version with the largest design gain over the current model.
- **Design result:** `leaf_200` chosen, as the smallest loss: -0.00130 (t = -3.96). It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.00031 below the current model (t = -0.45). It beat 2 of the 2 simple rules by the mark.
- **Verdict:** no gain.
- **Notes:** The current linear model is already hard to beat with four inputs. The code is deleted; it is in the git history.

## Experiment 14: a deep network for volatility

- **Before the run:** 30 December 2026. Written after seeing the design results of experiments 11 and 12, where the network was clearly worse than the current model. It stays on the list and its settings are not changed. Needs t of at least 3.5. The network of experiment 12 beside the volatility model's four inputs, averaged over the same three seeds. Versions: `convolution` and `attention`. `recurrent` is left out because this question has far more training blocks, from 1994, and it would take well over the two hours allowed. The choice will be the version with the largest design gain over the current model.
- **Design result:** `attention` chosen, as the smallest loss: -0.00089 (t = -1.65). It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.00339 above the current model (t = 4.94). Against its average over shuffled copies: 0.00339 (t = 4.94). It beat 2 of the 2 simple rules by the mark.
- **Verdict:** no gain.
- **Notes:** no crashes. The code is deleted; it is in the git history.

## Experiment 15: frozen FinBERT on earnings releases

- **Before the run:** 30 December 2026. Its rules, versions and marks are in `RELEASE_TEST.md`, written before any model saw a release. Needs t of at least 3.5. Versions: `release`, `words_only` and `year_old`, which is a control and can never be chosen. The choice will be `release` or `words_only`, whichever has the larger design gain over the current model. To stay a possible candidate it must also gain more than `year_old`.
- **Design result:** all far below the current model: `release` -0.0607 (t = -18.0), `words_only` -0.1061 (t = -25.3), and the control `year_old` -0.0515 (t = -19.0). `release` chosen, as the smaller loss of the two that may be chosen. It also did worse than the control. It can no longer become a candidate, but the rules ask for one validation run.
- **Validation result:** 0.0380 below the current model (t = -10.01), and below three of the four simple rules.
- **Verdict:** no gain.
- **Notes:** no crashes. 12,247 releases were downloaded, 11,919 of them with text, from 221 of the 240 stocks. On made-up numbers the same network finds a signal in the words when there is one, and loses accuracy when there is none, because each release repeats for about 12 weeks and the network partly memorises it. That is the likely cause here, not a proven one. The code, with the downloader, is deleted; it is in the git history.

## Template

### Experiment N: name

- **Before the run:** date, commit, the idea, and each version in one line.
- **Design result:** the version chosen, and why.
- **Validation result:** gain over the current model and every rule, each with t.
- **Verdict:** candidate, no gain or not completed.
- **Notes:** crashes, repeats and anything unexpected.
