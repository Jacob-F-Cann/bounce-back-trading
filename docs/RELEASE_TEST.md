# Experiment 15: a frozen FinBERT on earnings press releases

Written 30 December 2026, before any model was trained on a release. Only size, speed and readability had been looked at, on 40 releases. `NIGHT_RULES.md` applies too, with the higher mark for added experiments: t of at least 3.5.

## Question

Do the words of a company's last earnings release help to say whether its stock will have a 5% day next week, beyond what the current model already uses?

## Data

- The first exhibit 99 of every 8-K filing with item 2.02, for the stocks in `universe.txt`, from 23 August 2004 to the end of 2017. Later releases are not downloaded, because those dates are locked.
- A release counts from the first trading day after its filing date, so its whole text was public before that day's close.
- A stock with no readable release yet gets zeros and a marker that says so. No row is dropped.

## Model

- FinBERT stays frozen, at the revision fixed in `finbert.py`. It reads the first 1,536 tokens of a release in three pieces. The average of its last layer over those tokens gives 768 numbers.
- Only small final layers are trained, as a classifier: 768 numbers to 32, joined with the current model's ranked inputs, then 32 units and one output. Fixed number of passes, averaged over seeds 0 to 2.
- Training is walk-forward, on the same rows as the current model.

## Versions

| Version | What it sees | Purpose |
|---|---|---|
| `release` | The last release and the current inputs | The idea |
| `words_only` | The last release alone | Shows what the words hold by themselves |
| `year_old` | The release from about a year earlier and the current inputs | A control; it can never be chosen |

FinBERT may simply recognise the company. If `year_old` does as well as `release`, the gain comes from knowing the company, not from its news.

## Marks

Those of the night rules, with t of at least 3.5 and against the current model averaged over three shuffled copies too. On the design dates the chosen version must also have a larger gain than `year_old`.

## Known weakness

FinBERT learned language from text written up to about 2018 or 2019. It may know how some companies fared later, so a gain on dates before then can be partly hindsight. A pass here therefore needs a test on later dates more than any other experiment does. Its licence also allows non-commercial use only.

## Result

Run on 30 December 2026. **No gain.** AUC against the current model:

| Version | 2006 to 2012 | t | 2013 to 2017 | t |
|---|---|---|---|---|
| `release` (chosen) | -0.0607 | -18.0 | -0.0380 | -10.0 |
| `words_only` | -0.1061 | -25.3 | not run | |
| `year_old` (control) | -0.0515 | -19.0 | not run | |

The last release did worse than one from a year earlier, so nothing here suggests that the news in a release helps. `words_only` had an AUC of 0.727, well above chance, which fits FinBERT recognising the kind of company. This says that these final layers, on this much text, do not help. It does not show that releases hold nothing useful.
