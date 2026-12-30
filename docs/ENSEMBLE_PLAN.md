# Ensemble score: plan for later

Nothing here is built. It is a plan to agree on before any code or test.

## Goal

One score from 0 to 100 for a chosen stock, made from what every model says about it, with a chart of how much each model added.

## Main risk

The ensemble can only be as good as what goes in. The two models that work say how much a stock will move, not which way. The model that predicts returns passed narrowly and is not trusted. So the score may turn out to be a risk score, and a result of "no better than its parts" is likely and valid.

## Choose the target first

| Target | Meaning of a high score | View |
|---|---|---|
| Next month's return above SPY, divided by the stock's volatility, ranked per date | Better reward for the risk | Recommended: it can use all three models |
| Next month's return above SPY, ranked per date | Higher return | Rests on the weakest model |
| Largest fall next month | Safer | Most likely to work, but it is a risk score |

## Inputs

- The out-of-sample output of each model: chance of a 5% day, of high volatility, and of beating the market.
- The simple rules those models had to beat, and the screen score.
- All as per-date ranks. Only out-of-sample outputs may be used: a model's score on rows it learned from looks better than it is.

## Model

Regularised linear regression (ridge) with few inputs. It is stable, and each model's share of the score can be read off directly. Boosted trees only if ridge passes and there is a clear reason.

## Dates

The 5% day model has out-of-sample scores from March 2006, so the ensemble starts there.

| Step | Dates | Use |
|---|---|---|
| Design | 2006 to 2012 | Fit, and choose settings |
| Validate | 2013 to 2017 | Compare a short list of versions written down first |
| Final test | 2018 to November 2022 | Run once |
| AI era | From 30 November 2022 | Caution only |

Leave a gap between steps as long as the outcome window. The final dates are not fully untouched: each single model has already been scored on them, and the volatility model was designed on 2015 to 2020. Say so in the result.

## Pass mark, fixed before the run

- At least 24 monthly test dates.
- Beats every one of these with t of at least 3.0: each single model, a plain average of their ranks, 1-year volatility, momentum and the screen.
- The top fifth still does better after trading costs.
- Report the size of the gain, results by period, and the AI-era check whatever the verdict.

## In the app

- Stock page: the score and a waterfall with one bar per model.
- Models page: predicted against actual by tenth, weights, and skill over time.
- If it fails, show it as not proven and do not rank with it.

## Before starting

1. Pick the target.
2. Look for a list of past index members that includes failed companies. Survivorship bias hurts this model most, because it predicts returns.
3. Write the test rules in their own file and commit them before the first run.
