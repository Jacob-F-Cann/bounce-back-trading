# Night rules: experiments run without supervision

Written 30 December 2026, before any night experiment. They bind any agent that works on this project unattended, including one started by Claude Duet. `CLAUDE.md` applies too. If the two disagree, follow the stricter one.

## Merging and releasing

- **Never merge into `main`, push to it, tag a version or publish a release.** Only Jacob decides those, in a daytime session.
- The agent may merge a feature branch into `dev`, through a pull request, when all of these are true:
  - every GitHub test passes;
  - the change holds only experiment code, its tests and the log;
  - nothing in "Never touch" below has changed.
- A failed experiment is merged as a log entry only. Its code is deleted, not kept.
- Never force-push, and never delete a branch. Pruning happens after a release, by day.
- If a merge is blocked or conflicts, leave the pull request open and report it. Do not work around it.

## Never touch

- `config.py`, `features.py`, `earnings.py`, `model.py`, `risk.py`, `jump.py`, `universe.txt`, `earnings.csv` and `past_scores/`. The app and the 2027 test depend on them.
- The app: `app.py`, `app_pages/`, `ui/` and `.streamlit/`.
- Any gate, seed, pass mark or existing test, and any rules file in `docs/`, including this one.
- `data/` and `artifacts/`: read only. Headline collection writes there every evening.

No downloads, new packages, messages to anyone, purchases, or broker connections.

## Which dates may be used

| Dates | Night use |
|---|---|
| Up to the end of 2012 | Design: compare the versions an experiment lists |
| 2013 to 2017 | Validation: each experiment scores its one chosen version here, once |
| 2018 to November 2022 | Locked. One daytime test per candidate, only when Jacob asks |
| 30 November 2022 to December 2026 | Locked. The AI era, and the used-up final test of the 5% day model |
| 2027 | Sealed for `JUMP_TEST_2027.md` |

- `stockrec experiment` cuts off prices and filings before any input, label or score is made: after 2012 for a design run, after 2017 for a validation run. Never load prices any other way.
- Models learn walk-forward, as now: only from outcomes known before each test block, with the same gap.
- These dates are not untouched. The current models were scored on them once, and the volatility model was designed partly on 2015 to 2017. So nothing found here is proof.

## Questions allowed

Only the two that already work: 5% days and high volatility.

Not allowed at night: predicting returns, because today's list leaves out failed companies; the ensemble, because its target is not chosen; and headline tone, because its data is still being collected.

## The experiments

Run them in this order. Each may compare at most three versions on the design dates, and those versions are written in the log before the first run. Use only packages already installed.

| # | Question | Idea | Why it might help |
|---|---|---|---|
| 1 | 5% day | Average the ranks of the boosted trees and a logistic regression | Two kinds of model make different mistakes |
| 2 | 5% day | Add how many 5% days the stock had in the last 63 and 252 days | Volatility can hide a few large jumps |
| 3 | 5% day | Give recent years more weight in training | Markets change |
| 4 | 5% day | Add SPY's volatility, unranked | What matters may differ in calm and stormy markets |
| 5 | 5% day | A small neural network, averaged over five fixed seeds | Smoother than trees |
| 6 | High volatility | Boosted trees on the same four inputs | The current model is linear |
| 7 | High volatility | Add the usual earnings move and days since the last report | Reports cause many large moves |
| 8 | High volatility | Predict next month's volatility as a number, then rank it | Uses more than top fifth or not |

Experiment 8 waits until a daytime change adds its outcome to `make_labels`. Skip it until then.

### Added by day, 30 December 2026

Jacob asked for simple models as well as complex ones, after experiments 1 to 6 had been seen. These follow the same rules, but because they are extra tries, each needs t of at least **3.5** where the marks below say 3.0.

| # | Question | Idea | Why it might help |
|---|---|---|---|
| 9 | 5% day | Logistic regression on the current inputs | The simplest model; shows what the trees add |
| 10 | 5% day | Logistic regression whose inputs may bend (splines) | Curves without the trees' steps |
| 11 | 5% day | A random forest | Many separate trees, less tied to the last ones built |
| 12 | 5% day | A deep network that reads each stock's last 63 days, with the current inputs | Finds its own patterns in the path of moves |
| 13 | High volatility | A random forest on the same four inputs | Another kind of tree model |
| 14 | High volatility | The deep network of experiment 12 | The same idea for the other question |
| 15 | 5% day | FinBERT, frozen, with small trained final layers, on earnings press releases | Reads what companies said, which prices may not hold yet |

Experiment 15 waits: it has no text to learn from. Saved headlines start in December 2026, so they have no past. Earnings press releases on the SEC's site go back to 2004, but fetching them is a large download that Jacob must approve by day. It then needs its own rules, because FinBERT itself learned from text written long after 2004 and may know how some stories ended.

Adding, replacing or repeating an experiment needs Jacob's approval by day. Every past experiment still counts as a try.

## What counts as a candidate

On the validation dates, with the same stocks and dates for every model, all of these are needed:

- AUC gain over the **current model** of at least 0.005, with t of at least 3.0 across test dates.
- AUC gain over every simple rule that the current model had to beat, with t of at least 3.0.
- A gain over the current model on the design dates too.
- At least 200 weekly dates for 5% days, or 50 monthly dates for high volatility.

If nothing here truly worked, the chance of at least one false candidate among eight would be about 1 in 100. The six added ones that can run now raise that by about 1 in 700, because of their higher mark. That assumes the dates are independent, so the real chance is somewhat higher.

**A candidate is not a better model.** It has earned a daytime test and nothing else. It must never appear in the app, and the report must not call it proven. "No gain" is a valid and likely result.

### Luck from row order

The 5% day model sets aside a random tenth of its training rows, picked by position, to decide when to stop learning. So the order of the rows changes its scores. Measured on 30 December 2026, on 2006 to 2012 only:

- Shuffling the rows moved some single scores by up to 0.29, but the average AUC by 0.001 or less.
- Averaging five shuffled copies of the same model beat the original with t = 3.8, though by only 0.0016.

So a high t alone proves nothing here, and:

- Rows are sorted by date, then ticker, before every fit, for the current model and the new one.
- If the new model averages several fits, it must also beat the current model averaged over as many shuffled copies, by the same marks. This applies to experiments 1 and 5.

## Each night

1. Read the log. Do the next experiment that is not finished. **At most two a night**, unless Jacob is there and starts a loop, which may go through the whole list.
2. Work on a feature branch from `dev`, in its own git worktree.
3. Write and commit the log entry, with its versions, **before** the first run.
4. Run the design dates, choose one version, commit that choice, then run the validation dates once.
5. Record the result whatever it is, including crashes and abandoned runs.
6. Run every test and the linter.
7. Stop at 6:00, or after two hours on one experiment.

A run that crashed before showing any validation score may be fixed and repeated, and the log says so. If the design run had already been scored, `--period design --repeat` scores the fixed file once more. Fixing means repairing a crash or a bug, never changing a setting or version because its result was poor. Once a validation score has been seen, that experiment is finished. If a bug is found afterwards, record it and leave the decision to Jacob.

Stop for the night and report if a test fails for a reason the agent does not understand, if locked dates were read, or if these rules do not cover the situation.

## The log and the morning report

`docs/NIGHT_LOG.md` gets one entry per experiment: number, date, commit, versions, the version chosen and why, design and validation dates, AUC for the current model, the new one and every rule, gains with t, and the verdict: "candidate", "no gain" or "not completed".

The morning report gives, in plain words: what ran, every result including failures, how many of the list are done, what was merged into `dev`, and anything that needs a decision.

## After a candidate

1. Jacob decides whether to test it. If so, its exact version is frozen, and its own rules file is committed first.
2. It is scored once, by day, on 2018 to November 2022. At most one candidate per question gets this test.
3. Those dates are not fully untouched either. Real proof needs dates that have not happened yet, and 2027 is taken, so the earliest is 2028.

## Running an experiment

Write `experiments/e01_blend.py` (number, then a short name) with `NUMBER` and `VERSIONS`, a dictionary of up to three `stockrec.night.Version`. Then, from the project folder:

```
stockrec experiment experiments/e01_blend.py --period design
stockrec experiment experiments/e01_blend.py --period validation --version NAME
```

In a separate worktree, use that worktree's code and the main folder's Python and saved prices:

```
PYTHONPATH="$PWD/src" MAIN/.venv/bin/stockrec experiment FILE --period design --cache MAIN/data/cache
PYTHONPATH="$PWD/src" MAIN/.venv/bin/pytest
```

The command scores the current model and the new one on the same rows, applies the marks above and adds every result to `docs/night_results.csv`. It refuses:

- a second design run, except one repeat after a fix, and any second validation run;
- a validation run without a design run, or after the experiment file has changed;
- an experiment that is not listed, or more than three versions;
- new inputs that change when later prices are hidden after any of three dates.

Never edit or delete `docs/night_results.csv`, and never score a model on these dates outside the command. It cannot check everything: the limit of two a night, the log and the merging rules are up to the agent.

## Start

Jacob approved starting on 30 December 2026, without first watching a run. Night work may begin once this file and the code are on `dev`.
