# Night log

One entry per experiment, following `NIGHT_RULES.md`. The numbers are in `night_results.csv`. Write the first part before the first run.

## Experiment 1: blend of trees and logistic regression

- **Before the run:** 30 December 2026. Two kinds of model may make different mistakes, so the average of their per-date ranks may beat either. The trees keep the current settings; the logistic regression is the project's own. Versions: `equal` (half each), `mostly_trees` (three quarters trees) and `mostly_logistic` (one quarter trees). It averages two fits, so it must also beat the current model averaged over two shuffled copies. The choice will be the version with the largest design gain over the current model.
- **Design result:** `equal` chosen, as the largest gain over the current model: 0.0014 (t = 2.27). Against the averaged current model it gained 0.0006 (t = 1.01).

## Template

### Experiment N: name

- **Before the run:** date, commit, the idea, and each version in one line.
- **Design result:** the version chosen, and why.
- **Validation result:** gain over the current model and every rule, each with t.
- **Verdict:** candidate, no gain or not completed.
- **Notes:** crashes, repeats and anything unexpected.
