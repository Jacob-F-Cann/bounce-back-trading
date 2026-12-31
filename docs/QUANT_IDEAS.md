# Ideas from published quant strategies

Started 31 December 2026, before any of these was scored. Jacob asked for experiments overnight, inspired by the GitHub repository `Carm1ne6/quant-strategies` and applied to this project's forecasts. Only its descriptions and the papers it names were read. None of its code was run or copied.

**Question:** the same as in `MODEL_SEARCH.md`: a 5% day next week. The repository's strategies trade; this project does not, and earlier tests found no way to forecast direction. So its ideas are used only as inputs that may say how much a stock will move.

| Group | Idea | Source |
|---|---|---|
| `own` | The part of a stock's moves the market does not explain, how stretched it is, and its beta on falling days | Avellaneda and Lee 2010; Frazzini and Pedersen 2014 |
| `trend` | Past return for its volatility over 1, 3 and 12 months, and how straight the path was | Moskowitz, Ooi and Pedersen 2012 |
| `alphas` | Price and volume patterns like formulas 2, 18, 40, 44 and 101 | WorldQuant, "101 Formulaic Alphas", 2015 |
| `vix` | The VIX, its change, and its gap to actual volatility | Bollerslev, Tauchen and Zhou 2009 |

Not used: following funds' holdings, insider purchases, futures positions and short volume. They need new downloads. Currency carry, pairs and position sizes do not fit the question.

## Rules

- `MODEL_SEARCH.md` applies: only 2006 to 2017 is scored, every try is saved, and 2018 onward stays held out.
- The mark to beat is the best single model so far, `r5-boosted-27`: 0.8471 refitted yearly, 0.8480 refitted every 63 days. The best blend has 0.8488.
- **A gain under 0.0005 counts as nothing**, because the order of the rows alone can move the average by up to 0.001.
- At most six rounds. The loop stops after two rounds in a row without a gain, or when usage reaches 60% of the 5-hour limit or 35% of the week.
- Nothing is merged into `dev`, `main` or the app overnight.

**Code:** `own`, `trend`, `vix` and `seasons` are in `quant_inputs.py`. The code of `alphas`, `shape`, `factors` and `links`, and of rounds six and nine that tried them, was removed when the search ended. It is in the git history at commit `189e6ec`.

## Results

### Round 6: one group at a time

Refitted yearly. The model to beat scores 0.8471 with the same settings.

| Added | AUC | Gain |
|---|---|---|
| `own+trend+vix` | 0.8479 | +0.0008 |
| `trend+alphas+vix` | 0.8478 | +0.0007 |
| `vix` alone | 0.8477 | +0.0006 |
| `trend` alone | 0.8477 | +0.0005 |
| All four | 0.8476 | +0.0005 |
| `own+alphas+vix` | 0.8475 | +0.0004 |
| `own` alone | 0.8474 | +0.0003 |
| `alphas` alone | 0.8472 | 0.0000 |
| `own+trend+alphas` | 0.8471 | 0.0000 |

The VIX and trend help a little; the WorldQuant patterns do not. The best is barely above the mark and is the best of nine tries. In most runs the gain is larger in the later years than in the earlier ones, so it is not steady. Round 7 first checks how much a random seed alone moves the score.

### Round 7: is it luck, and does tuning help?

The same two models with four random seeds each (seed 0 is round 6's):

| Inputs | Lowest | Mean | Highest |
|---|---|---|---|
| Round 5's | 0.8471 | 0.8472 | 0.8473 |
| With `own+trend+vix` | 0.8476 | 0.8478 | 0.8480 |

- **The gain is not from the random seed:** every new model beat every old one, by 0.0006 on average. The inputs were still picked on these same years, so the true gain is probably smaller.
- **Tuning added nothing.** The best of 14 new settings scored 0.8471, below the settings already in use. This counts as the first round without a gain.

Round 8 gives the three groups to all seven members of the best blend, and compares each with its old self.

### Round 8: the best blend with the new inputs

Same seven models and settings as `r5-blend`, with `own+trend+vix` added to each.

| Model | Refitted | Before | After | Gain |
|---|---|---|---|---|
| Best single trees | yearly | 0.8471 | 0.8479 | +0.0008 |
| Best single trees | every 63 days | 0.8480 | 0.8488 | +0.0009 |
| Blend | yearly | 0.8484 | 0.8488 | +0.0004 |
| Blend | every 63 days | 0.8488 | **0.8494** | +0.0006 |

- The best score yet, and one set of trees now equals the old blend.
- Every member gained when refitted every 63 days, by 0.0003 to 0.0009. Refitted yearly, two of the three networks did not.
- The blend's top fifth caught slightly fewer 5% days than before: 27.3% against 27.4%.

Round 9 adds four more groups to the best single trees. The mark is 0.8488.

| Group | Idea | Source |
|---|---|---|
| `shape` | Whether volatility comes from few days or many, from falls or rises, and whether it repeats | Skew and semivariance studies |
| `factors` | What five shared movements of all the stocks leave over | Avellaneda and Lee's eigenportfolios |
| `links` | How a stock moves with the VIX and with SPY | Volatility strategies in `ruuOnChain/101-Quant-Strategies` |
| `seasons` | The largest move in the same week of the last three years | Its calendar strategies |

### Round 9: four more groups on the best single trees

Refitted every 63 days. The mark is 0.8488.

| Added | AUC | Gain |
|---|---|---|
| `seasons` alone | 0.8493 | +0.0005 (0.00048) |
| `shape+factors+seasons` | 0.8492 | +0.0004 |
| All four | 0.8492 | +0.0004 |
| `factors+links+seasons` | 0.8492 | +0.0003 |
| `shape+links+seasons` | 0.8490 | +0.0002 |
| `shape+factors+links` | 0.8489 | +0.0001 |
| `links` alone | 0.8487 | -0.0002 |
| `factors` alone | 0.8482 | -0.0006 |
| `shape` alone | 0.8482 | -0.0007 |

- **No gain by the rule set beforehand:** the best is just under 0.0005, and it is the best of nine tries. This is one round without a gain.
- `seasons`, the largest move in the same week of the last three years, is in all five of the best runs. The other three groups add nothing.
- The run was stopped once, before any score was saved, because the computer's fan was loud. It was started again unchanged.

Round 10 adds only `seasons` to every member of the best blend, whose mark is 0.8494, and refits the single trees with two more random seeds, with and without it. If the blend gains less than 0.0005, the search stops.

### Round 10: the best blend with the same week of past years

Refitted every 63 days, with `seasons` added to each of the seven members.

| Model | Before | After | Gain |
|---|---|---|---|
| Blend | 0.8494 | 0.8498 | +0.0004 |
| Blend of the trees only | 0.8490 | 0.8493 | +0.0003 |
| Best single trees, seed 0 | 0.8488 | 0.8493 | +0.0005 |
| Best single trees, seed 1 | 0.8487 | 0.8492 | +0.0005 |
| Best single trees, seed 2 | 0.8485 | 0.8489 | +0.0004 |

- **No gain by the rule set beforehand.** The blend rose by 0.00038, under the 0.0005 mark. This is the second round in a row without a gain, so the search stops.
- `seasons` helped the single trees with all three seeds, by 0.00048 on average. It is probably a real effect, and too small to matter.
- The blend's top fifth caught 27.4% of stocks with a 5% day, against 27.3% before.

## Conclusion

Ideas from the two repositories moved the best score from 0.8488 to 0.8494 by the rule, or 0.8498 counting a last step too small to accept. What helped was the VIX, trend, the stock's own part of its moves, and slightly the same week of past years. The formulas from WorldQuant, the shape of volatility, shared factors and links to the VIX did not.

These scores are on 2006 to 2017, the same years used to choose the models, so they are flattering. Nothing here was scored on 2018 or later, and nothing is in the app.
