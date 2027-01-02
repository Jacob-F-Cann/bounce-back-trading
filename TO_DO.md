# To do

Open tasks for this project, written so that a new Claude chat can pick one up. Last updated 1 January 2027.

## How to use this file

**When to work from it without being asked.** All of these must be true:

- Jacob has not asked for anything else, and no question to Jacob is waiting for an answer.
- No other task or experiment is running.
- Usage is low: under 60% of the 5-hour limit and under 35% of the week. Check before each task. Never use paid extra usage.

**How to work.**

1. Read "Start here" below, then take the first open task under "Ready". Do one at a time.
2. Work on a feature branch from `dev`, in its own git worktree if the app or anything else is using the project folder.
3. Run every test and the linter. Merge into `dev` by pull request only when GitHub's tests pass.
4. Scratch the task out here with `~~text~~`, add the date and the result or pull request, and move it to "Done". Record failures and "no gain" too.
5. Add new tasks as they come up, under the right heading, with what "done" looks like.
6. Stop and tell Jacob if a task turns out to need a decision, or a test fails for a reason you do not understand.

**Never without Jacob asking in the chat at that time**, even though they are listed here:

- Merge or push to `main`, tag a version or publish a release.
- Score any model on dates from 2018 on, or on 2027.
- Anything under "Needs Jacob" or "Waiting".

If nobody is at the computer, `docs/NIGHT_RULES.md` applies too, and the stricter rule wins: for example, no downloads and no changes to the app. Keep the computer quiet at night: one job at a time on two cores.

## Start here

| Read | For |
|---|---|
| `CLAUDE.md` | The rules for every change |
| `README.md` | What the app does, and how to install, run and query it |
| `docs/CONTRACT.md` | Schemas and function signatures. Change it in the same commit as an interface |
| `docs/ROADMAP.md` | The phases, what is decided and what is ruled out |
| `docs/MODEL_SEARCH.md`, `docs/VOLATILITY_SEARCH.md`, `docs/NIGHT_LOG.md`, `docs/CALM_AND_STORMY.md` | What has been tried for the models, and the scores |
| `docs/NIGHT_RULES.md` | Unattended work |
| `docs/JUMP_TEST_2027.md`, `docs/NEWS_TEST.md` | Tests that are fixed in advance and must not be changed |
| `docs/STRATEGY_PLAN.md`, `docs/ENSEMBLE_PLAN.md` | Plans that are on hold |
| `data/build_log.md` | Every prompt so far with its result. Private, only on Jacob's computer, and complete up to 31 December 2026 |
| Claude's memory for this project | Jacob's decisions and preferences. Claude Code on Jacob's computer loads its index, `MEMORY.md`, by itself |

`docs/PLAN.md` is the old build plan. Skip it.

Decisions that are easy to miss, for a chat without that memory:

- **Git flow:** features go into `dev`. `main` holds releases only. After a release, delete the feature branches that are in it. Never touch `connor-initial` or `dashboard-v1`.
- **Experiments** means tuning many machine learning models, ranked by validation score on 2006 to 2017. 2018 onward stays held out until Jacob asks.
- **The public app** shows simulated prices only. Real prices are for the app on Jacob's own computer, and no Yahoo prices go in this repository.
- **Swing strategies** are stopped, with no edge found. They reopen only with prices of failed companies.
- **Price ranges** are recorded as not proven. Do not retest the week alone.

## Ready

- [ ] **Does learning from every day help the app's own 5% day model?** Same settings and inputs as the app, with five times the rows in a leaf, refitted every 63 days on 2006 to 2017. Write the rule in `docs/MODEL_SEARCH.md` first. Done when the score is recorded against 0.8316. It changes nothing in the app.

## Needs Jacob

- [ ] **Release what is in `dev`** through a pull request into `main`, once there is something new worth releasing. After v0.9.0 only search results and a label fix on the Visualizations page are waiting. Before it: raise the version in `pyproject.toml` and `uv.lock`, and write the notes. After it: check the online app, reboot it if it still shows the old version, and prune released branches. *Ask first, every time.*
- [ ] **Switch "Lock Main" and "Lock Releases" back on** in the GitHub rulesets. Jacob is leaving them off for now.
- [ ] **Night experiment 8:** whether to add its outcome, next month's volatility as a number, to `make_labels`. It changes no score, but `past_scores/about.json` needs a new fingerprint. Simplest before the 2027 rules freeze on 8 January. The volatility search tried the idea another way, and plain yes or no did better, so it is hardly worth doing now.
- [ ] **Whether pages should open at the top** after "Open" is clicked on a Market tile. Jacob was not sure yet.
- [ ] **Whether a model from the search should replace the app's,** or be tested on dates from 2018 on. For volatility the simplest choice is the app's model with the `expected` inputs: 0.8958 against 0.8873 on 2006 to 2017.
- [ ] **The ensemble's target** (`docs/ENSEMBLE_PLAN.md`).
- [ ] **Whether to delete the old `stock-recommender` branch** on GitHub. Everything in it is in v0.6.0.
- [ ] **GIFs of the app with real prices,** for Jacob's website.

## Waiting

- [ ] **Headlines five evenings in a row,** then mark roadmap phase 0 as done. Check `data/collections.csv`.
- [ ] **Scorecard of saved rankings.** Needs 12 weekly runs with real prices; the first was saved on 31 December 2026. Opening the app locally once a week is enough.
- [ ] **Prices of failed companies.** Needs a usable free source. Until then, no test of returns or profits can be trusted.
- [ ] **The 2027 test of the 5% day model:** once, after the close of 7 January 2028. The headline tone test is January 2028 at the earliest.

## Done

- ~~Release v0.6.0~~ 31 December 2026, [release](https://github.com/Jacob-F-Cann/bounce-back-trading/releases/tag/v0.6.0).
- ~~Icons beneath the page titles, and more sidebar options~~ 31 December 2026, [pull request 33](https://github.com/Jacob-F-Cann/bounce-back-trading/pull/33).
- ~~One database instead of two~~ 31 December 2026, [pull request 34](https://github.com/Jacob-F-Cann/bounce-back-trading/pull/34).
- ~~Remove the nested `stock-recommender/` folder~~ 31 December 2026. It held only caches and an old copy of `.venv`. It is in the Trash on Jacob's computer.
- ~~Change how the 5% day models learn~~ 1 January 2027, `docs/MODEL_SEARCH.md`, rounds 12 and 13. Learning from every day took the best blend from 0.8511 to 0.8520. Learning the order within a date gave no gain.
- ~~Try the earnings inputs on 5% days~~ 1 January 2027, `docs/MODEL_SEARCH.md`. Best blend 0.8511 against 0.8498. The best trees alone did not gain enough to count.
- ~~Show the volatility search on the Visualizations page~~ 1 January 2027. A switch above the scores chooses between the two searches.
- ~~Search models for high volatility~~ 1 January 2027, `docs/VOLATILITY_SEARCH.md`. 129 tries on 2006 to 2017 only. Best blend 0.9024 against 0.8873 for the app's model. Nothing is in the app.
- ~~Put the quant ideas search into `dev`~~ 31 December 2026. Four groups of inputs kept, four removed. The Visualizations page now counts all 351 tries.
- ~~Finish the quant ideas search~~ 31 December 2026. Best blend 0.8494 against 0.8488 before, on 2006 to 2017 only. Rounds nine and ten gave no gain, so it stopped.
- ~~Release v0.7.0~~ 31 December 2026, [release](https://github.com/Jacob-F-Cann/bounce-back-trading/releases/tag/v0.7.0). Icons, sidebar options, one database, the longer watchlist and the finished search.
- ~~Merge `feature/price-ranges` into `dev`~~ 31 December 2026, [pull request 39](https://github.com/Jacob-F-Cann/bounce-back-trading/pull/39). The Evidence page shows the test as NOT PROVEN, and the app makes no such forecast.
- ~~Check that saving works after a live download~~ 31 December 2026. "Refresh prices" took about 30 seconds and saved a new run with prices up to 30 December, without a warning. The app leaves out the current day on purpose, because its prices may still change.
- ~~Show the selected stock on every page~~ 31 December 2026, [pull request 40](https://github.com/Jacob-F-Cann/bounce-back-trading/pull/40). Stock, Valuation and Models now share one choice.
- ~~Bring the prompt log up to date~~ 31 December 2026. `data/build_log.md` has all 151 prompts so far.
- ~~Bring `docs/ROADMAP.md` up to date~~ 31 December 2026. It shows what was released, what is stopped and what is open.
- ~~Moves around earnings~~ 31 December 2026. On the Stock page, for stocks with at least eight reports. On real prices all 239 stocks with filing dates typically move more around reports than at other times.
- ~~When do the models work?~~ 31 December 2026, `docs/CALM_AND_STORMY.md`. No clear difference between calm and stormy markets. A 5% day flag was right 14% of the time in calm markets and 50% in stormy ones, because big days are rarer in calm.
- ~~Chart titles on a phone~~ 31 December 2026. The "SYNTHETIC DATA" tag has its own line above the title, long titles wrap, and legends sit beneath the charts.
- ~~Release v0.9.0~~ 1 January 2027, [release](https://github.com/Jacob-F-Cann/bounce-back-trading/releases/tag/v0.9.0). Newer company accounts, the volatility search and its scores on the Visualizations page, and one more round of the 5% day search.
- ~~Release v0.8.0~~ 31 December 2026, [release](https://github.com/Jacob-F-Cann/bounce-back-trading/releases/tag/v0.8.0). The selected stock, moves around earnings, charts that fit a phone, and the price range test.
- ~~Newer accounts on the Valuation page~~ 31 December 2026. Nvidia, HP, Best Buy, Marvell and Teradyne now start from their latest filing. Eight stocks still do not.
- ~~Row order of the 5% day model~~ 31 December 2026. Rows are now always sorted, also when later dates are hidden. No score in use changed. Noted in `docs/JUMP_TEST_2027.md`.
