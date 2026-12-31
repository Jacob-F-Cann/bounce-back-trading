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
