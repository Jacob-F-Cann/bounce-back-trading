# Equations and assumptions

The app's Equations page shows this file, one tab per section. When a calculation in `src/stockrec`
changes, change its equation here in the same commit. Setting values are in the page's settings table.

## Symbols

One stock on trading day $t$. A stock index $i$ appears only where stocks are compared.

| Symbol | Meaning |
|---|---|
| $P_t,\ H_t,\ L_t,\ V_t$ | Closing price, high and low, adjusted for splits and dividends, and volume |
| $r_t$ | Daily return |
| $M$ | The benchmark, SPY |
| $s_n(\cdot)$ | Sample standard deviation of the last $n$ values, dividing by $n-1$ |
| $\sigma_n$ | Yearly volatility measured over $n$ days |
| $x_j,\ \tilde{x}_j$ | Input $j$, before and after ranking |
| $y,\ \hat{p}$ | What happened (1 or 0), and the model's chance of it |

**Daily return:** the change from one close to the next.

$$
r_t = \frac{P_t}{P_{t-1}} - 1
$$

**Assumptions**

- Days are SPY's trading days. A gap of up to 5 days keeps the last price. Longer gaps stay empty.
- Everything dated $t$ uses only what was known at the close of day $t$.
- The stock list is today's. Companies that failed or were bought are missing (survivorship bias), so past results look better than they were.

## Inputs

### Price inputs

**Past return:** over $n = 5,\ 21,\ 63$ days.

$$
R_n = \frac{P_t}{P_{t-n}} - 1
$$

**Past-year return (momentum):** skips the last month, which often reverses.

$$
\mathrm{MOM} = \frac{P_{t-21}}{P_{t-252}} - 1
$$

**Volatility:** the size of daily swings, as a yearly figure, for $n = 21,\ 63,\ 252$.

$$
\sigma_n = \sqrt{252}\; s_n(r)
$$

**Distance from the 200-day average:** 20% or more above it is tagged "frothy".

$$
D_{200} = \frac{P_t}{\frac{1}{200}\sum_{k=0}^{199} P_{t-k}} - 1
$$

**Distance from the 1-year high:**

$$
DD_{252} = \frac{P_t}{\max_{0 \le k < 252} P_{t-k}} - 1
$$

**RSI:** gains as a share of all movement over 14 days. $\bar{g}$ and $\bar{\ell}$ are plain averages of the daily gains and losses.

$$
\mathrm{RSI} = 100\,\frac{\bar{g}}{\bar{g} + \bar{\ell}}
$$

**Volume trend:** this week's trading value against the last 3 months'.

$$
VT = \ln \frac{\frac{1}{5}\sum_{k=0}^{4} P_{t-k}V_{t-k}}{\frac{1}{63}\sum_{k=0}^{62} P_{t-k}V_{t-k}}
$$

**Beta:** how strongly the stock moves with the market, over 126 days.

$$
\beta = \frac{\mathrm{Cov}(r, r_M)}{\mathrm{Var}(r_M)}
$$

**Daily high-low range:** root mean square over 21 days.

$$
HL_{21} = \sqrt{\frac{1}{21}\sum_{k=0}^{20} \left(\ln \frac{H_{t-k}}{L_{t-k}}\right)^2}
$$

### Earnings inputs

**Biggest move this week:** in units of a usual day.

$$
\mathrm{MAX}_5 = \frac{\max_{0 \le k < 5} \lvert r_{t-k} \rvert}{s_{63}(r)}
$$

**Usual earnings move:** the average over the last $m$ reports, up to 4 and at least 2. Report $f$ was filed on day $f$.

$$
ES = \frac{1}{m}\sum_{f} \left\lvert \frac{P_{f+1}}{P_{f-1}} - 1 \right\rvert
$$

**Report due:** 1 if a day exactly 252 trading days after a past filing is 1 to 8 days away.

$$
\mathrm{DUE} = \begin{cases} 1 & \text{if } 1 \le (f + 252) - t \le h_J + 3 \text{ for some } f \\ 0 & \text{otherwise} \end{cases}
$$

**Size of the move due, and days since the last report:**

$$
DS = \mathrm{DUE}\,\frac{ES}{\sigma_{63}}
$$

$$
SINCE = t - (f_{\text{last}} + 1)
$$

### Ranking

**Ranked input:** every model sees a stock's place among the $N_t$ stocks that day, not the raw value.

$$
\tilde{x}_{ij} = \frac{\mathrm{rank}_t(x_{ij})}{N_t} - \frac{1}{2}
$$

**Assumptions**

- A place in the ranking carries the signal. How far apart two stocks are is thrown away.
- Next year's report comes about 252 trading days after this year's. Real dates shift.
- A stock with any input missing is left out that day, not filled in.

## Models

### What each model predicts

You are assumed to buy at the close of day $t+1$, one day after the signal.

**Beats the market:** the return over the next $h$ days is above SPY's.

$$
y = 1 \quad \text{if} \quad \frac{P_{t+1+h}}{P_{t+1}} - \frac{P_{M,\,t+1+h}}{P_{M,\,t+1}} > 0
$$

**High volatility:** the stock is in the most volatile fifth over the next $h$ days.

$$
y = 1 \quad \text{if} \quad \frac{1}{N_t}\,\mathrm{rank}\big(s(r_{t+2}, \dots, r_{t+1+h})\big) > 0.8
$$

**5% day:** at least one daily move, up or down, is bigger than $J$ in the next $h_J$ days.

$$
y = 1 \quad \text{if} \quad \max_{2 \le k \le 1+h_J} \lvert r_{t+k} \rvert > J
$$

### Logistic regression: "Beats the market" and "High volatility"

**Chance:** a weighted sum of the ranked inputs, squeezed between 0 and 1. $\mu_j$ and $s_j$ are the mean and standard deviation of input $j$ in the training rows.

$$
\hat{p} = \frac{1}{1 + e^{-\eta}}
$$

$$
\eta = b_0 + \sum_j b_j z_j
$$

$$
z_j = \frac{\tilde{x}_j - \mu_j}{s_j}
$$

**Fitting:** find the weights that best explain past outcomes. The penalty $\alpha$ keeps them small.

$$
\min_{b_0,\,b}\; -\sum_i \Big[ y_i \ln \hat{p}_i + (1-y_i)\ln(1-\hat{p}_i) \Big] + \frac{\alpha}{2}\sum_j b_j^2
$$

$$
\alpha = 10
$$

### Boosted trees: "5% day"

**Chance:** many small decision trees, each correcting the ones before it. $\bar{y}$ is the share of training rows that were hits.

$$
\hat{p} = \frac{1}{1 + e^{-F(\tilde{x})}}
$$

$$
F(\tilde{x}) = F_0 + \nu \sum_{m=1}^{M} \mathrm{tree}_m(\tilde{x})
$$

$$
F_0 = \ln\frac{\bar{y}}{1-\bar{y}}
$$

**Each leaf of a new tree:** the total error in the leaf over its total uncertainty.

$$
\text{leaf} = \frac{\sum_{i} (y_i - \hat{p}_i)}{\sum_{i} \hat{p}_i(1-\hat{p}_i)}
$$

Step size $\nu = 0.05$, at most $M = 150$ trees, at most 3 splits deep, at least 200 rows in a leaf. With more than 10,000 rows, a random tenth of them is held back, and trees stop being added once they no longer help on it.

### Simple rules the models must beat

**5% day:** volatility, raised when a report is due.

$$
\sigma_{63}
$$

$$
\sigma_{63}(1 + \mathrm{DUE})
$$

$$
\sigma_{63}(1 + 2\,\mathrm{DUE})
$$

$$
\max\!\left(\frac{2.5\,\sigma_{63}}{\sqrt{252}},\ \mathrm{DUE}\cdot ES\right)
$$

**High volatility:** $\sigma_{63}$ and $\sigma_{252}$. **Beats the market:** $\mathrm{MOM}$ and the screen score.

### Screener

**Screen score:** the average place on four measures. $\mathrm{pct}$ is $\mathrm{rank}/N_t$.

$$
S = \frac{1}{4}\Big[\mathrm{pct}(\mathrm{MOM}) + \mathrm{pct}(-\sigma_{63}) + \mathrm{pct}(D_{200}) + \mathrm{pct}(DD_{252})\Big]
$$

**Final score:** mixes in $I$, the highest correlation with any watchlist name, from 0 to 1. A watchlist name has $I = 1$. With no watchlist names in the list, $w = 0$.

$$
\text{Final} = (1-w)\,\mathrm{pct}(S) + w\,I
$$

A stock is ranked only if it passes the limits on trading value, volatility and fall in the settings.

**Assumptions**

- The link between inputs and outcomes learned before the AI era still holds.
- In logistic regression each input acts on its own. Only the trees can combine inputs.
- Rows are treated as independent. Stocks move together and outcome windows overlap, so the model has less real information than its row count suggests.
- The Screener's equal weights are a choice, not something learned.

## Testing

### Keeping the future out

**Walk-forward:** to score a test block that starts on day $t_0$, train only on days up to:

$$
t_{\text{train}} \le t_0 - g - h - 2
$$

The last training outcome then ends more than $g$ days before the test starts. Test dates are $h$ days apart, so their outcome windows do not overlap. No date from the AI era trains a model or counts towards a pass.

### Scores

**Rank correlation (IC):** does a higher score go with a higher return above SPY, $R^{ex}$? Measured on each date.

$$
IC_t = \mathrm{Corr}\big(\mathrm{rank}(\hat{p}_i),\ \mathrm{rank}(R^{ex}_i)\big)
$$

**AUC:** the chance that a random hit scores above a random miss. $U$ is the sum of the hits' ranks, with $n_1$ hits and $n_0$ misses.

$$
\mathrm{AUC} = \frac{U - \frac{n_1(n_1+1)}{2}}{n_1 n_0}
$$

It is worked out per date and averaged. For "Beats the market", each date is ranked first and all dates are then pooled.

**t-statistic:** is an average over $T$ test dates clearly above zero? For the two warning models, $d_t$ is the model's AUC minus a simple rule's.

$$
t = \frac{\bar{d}}{s(d)/\sqrt{T}}
$$

**Flags:** a stock is flagged when it is in the top share $q$ of its date.

$$
\frac{\mathrm{rank}_t(\hat{p}_i)}{N_t} > 1 - q
$$

**Precision, recall and false alarm rate:** from counts of true and false positives and negatives.

$$
\text{Precision} = \frac{TP}{TP+FP}
$$

$$
\text{Recall} = \frac{TP}{TP+FN}
$$

$$
\text{False alarms} = \frac{FP}{FP+TN}
$$

**Return after costs:** the top group's average return above all tested stocks', less trading cost $c$ a side on the share $\tau_t$ of names that changed.

$$
\text{Net}_t = \bar{R}^{ex}_{\text{top}} - \bar{R}^{ex}_{\text{all}} - 2\,c\,\tau_t
$$

**Brier score:** the average squared miss of the stated chances. Lower is better.

$$
\mathrm{Brier} = \frac{1}{n}\sum_i (\hat{p}_i - y_i)^2
$$

### Pass marks

| Model | Must have |
|---|---|
| Beats the market | IC with $t \ge t_{\min}$, higher mean IC than both rivals, and a positive return after costs |
| High volatility | AUC above both rules with $t \ge t_{\min}$, and flagged stocks falling 10% or more at least 1.5 times as often as the rest |
| 5% day | AUC above all four rules with $t \ge t_{\min,J}$ |

Each also needs at least $T_{\min}$ test dates. "Beats the market" has passed, but narrowly, so the app does not rank with it.

**Assumptions**

- The $t$-statistic treats test dates as independent. Calm and stormy periods cluster, so the true certainty is lower.
- Costs are the same for every stock, and trades do not move the price.
- Passing on the past does not promise the same skill later.

## Explanations and charts

### Why a stock got its chance (SHAP)

**Adding up:** the model's score starts at an average, $\phi_0$, and each input pushes it up or down.

$$
\ln\frac{\hat{p}}{1-\hat{p}} = \phi_0 + \sum_j \phi_j
$$

**Logistic regression:** each push is the weight times the input.

$$
\phi_j = b_j z_j
$$

**Boosted trees:** the average change from learning input $j$, over every order in which the $K$ inputs could be learned. $v(A)$ is the expected score when only the inputs in $A$ are known.

$$
\phi_j = \sum_{A \subseteq \{1..K\} \setminus \{j\}} \frac{\lvert A \rvert!\,(K-\lvert A \rvert-1)!}{K!} \Big[ v(A \cup \{j\}) - v(A) \Big]
$$

**Assumptions**

- SHAP explains the model, not the market. A large push is not a cause.
- When inputs are related, such as 3-month and 1-year volatility, how the credit is split is partly arbitrary.
- The waterfall chart shows steps in percent. Their sizes depend on the order, largest first.

### Similar stocks

**Similarity:** the correlation of two stocks' returns above SPY over 126 days.

$$
\rho_{ab} = \mathrm{Corr}(r_a - r_M,\ r_b - r_M)
$$

### Price cone on the Stock page

**Cone:** the range that recent swings imply $k$ days ahead. $s_{63}$ is taken over daily log returns.

$$
P_{t+k} = P_t\, e^{\pm z\, s_{63} \sqrt{k}}
$$

$$
z_{50\%} = 0.6745
$$

$$
z_{80\%} = 1.2816
$$

**Assumptions:** no trend, log returns that are independent and bell-shaped, and unchanged volatility. Real returns have more extreme days. The cone is a range, not a forecast.

### Unusual moves on the Today page

**Times usual:** today's return over the usual daily swing of the 63 days before it. 2 or more, up or down, counts as unusual.

$$
u_t = \frac{r_t}{s_{63}(r_{t-1}, \dots, r_{t-63})}
$$

### Headline tone

**FinBERT:** a language model turns a headline into three scores, $a_c$, then into shares.

$$
p_c = \frac{e^{a_c}}{\sum_{c'} e^{a_{c'}}}
$$

$$
\text{Tone} = p_{\text{positive}} - p_{\text{negative}}
$$

**Word list (VADER):** adds up the ratings $\omega$ of the words in the headline, then squeezes the total between -1 and 1.

$$
\text{Score} = \frac{\sum \omega}{\sqrt{\left(\sum \omega\right)^2 + 15}}
$$

**Assumptions:** both judge the wording only, even if the headline is about another company. Neither has been tested against prices, so neither affects a ranking or a model.
