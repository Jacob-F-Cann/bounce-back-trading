# Jump warning: test plan, written before the final run

- Question: will a stock move 5% or more, up or down, in a single day within the next trading week (closes t+2 to t+6)?
- Data: 2022 is lead-in history only; rows start in January 2023. No COVID years. About 240 US stocks, including an AI-related group.
- Design dates: July 2023 to December 2024. Twelve questions were tried there, each with a logistic and a boosted-tree model.
- Chosen model: gradient boosting (depth 3, 150 rounds, learning rate 0.05, leaf 200) on per-date ranks of eight inputs: vol_63, vol_252, range_21, max5, esize, due5, due5size, since. Retrained every 63 trading days on all earlier rows.
- Rivals: vol_63; vol_63 x (1 + due5); vol_63 x (1 + 2 due5); max(2.5 daily sigmas, usual earnings move if due).
- Pass mark: weekly AUC gain over EVERY rival with t of at least 3.0 (raised from 2.0 because many questions were tried).
- Final run: test dates from 2025-01-01, once. No changes afterwards, whatever the result.

## Result of the one final run: PASS

99 weekly test dates, January 2025 to December 2026. 16 in 100 of all stock-weeks had a 5% day.

| Scorer | AUC | Of the top fifth, had a 5% day | Model's AUC gain (t) |
|---|---|---|---|
| Model | 0.844 | 45 in 100 | |
| vol_63 x (1 + due5) | 0.826 | 43 in 100 | 0.019 (9.27) |
| max(2.5 daily sigmas, usual earnings move) | 0.820 | 44 in 100 | 0.025 (7.17) |
| vol_63 x (1 + 2 due5) | 0.815 | 41 in 100 | 0.030 (10.77) |
| vol_63 | 0.807 | 43 in 100 | 0.038 (8.02) |

The gain is consistent but small in practice. The warning says nothing about direction. Most of its power comes from volatility and the earnings calendar. The stock list was chosen today, so failed companies are missing.

### How it did on parts of the list (description only, same final-test dates)

| Stocks | Any stock had a 5% day | Top fifth | Rest | AUC, model vs vol_63 x (1 + due5) |
|---|---|---|---|---|
| AI group | 42 in 100 | 67 | 35 | 0.779 vs 0.753 |
| Not AI | 11 in 100 | 28 | 6 | 0.807 vs 0.785 |
| Frothy: 20% or more above the 200-day average | 29 in 100 | 63 | 20 | 0.829 vs 0.810 |
| Frothy and AI | 49 in 100 | 64 | 44 | 0.759 vs 0.721 |

"Top fifth" is taken within each part. The model was not tuned on these.
