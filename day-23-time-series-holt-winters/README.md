# Day 23 — Time Series Forecasting: Holt-Winters Exponential Smoothing from Scratch

Forecast next year's monthly sales from 10 years of history — using only
NumPy. No statsmodels, no sklearn.

## The idea

Most real business data is a **time series**: a value measured over time.
Sales go up over the years (a *trend*) and repeat every year (a
*seasonality* — December is always high, February always low). A plain
average ignores all of that. Holt-Winters keeps three running estimates and
updates each one as new data arrives:

- **Level** `l_t` — where the series is right now.
- **Trend** `b_t` — how fast it is growing per month.
- **Seasonal** `s_t` — the bump for this month of the year (12 numbers, one
  per month, that repeat every year).

Each new observation nudges all three, and the three smoothing constants
`alpha`, `beta`, `gamma` (each between 0 and 1) decide how much weight the
newest observation gets versus history. High `alpha` = react fast to change;
low `alpha` = trust the long-run average.

## The maths (brief)

Additive Holt-Winters (seasonality adds a fixed amount, it does not scale
with the level):

```
l_t = alpha * (y_t - s_{t-12})            + (1-alpha) * (l_{t-1} + b_{t-1})
b_t = beta  * (l_t - l_{t-1})             + (1-beta)  * b_{t-1}
s_t = gamma * (y_t - l_{t-1} - b_{t-1})   + (1-gamma) * s_{t-12}
forecast h months ahead:  y_hat = l_t + h * b_t + s_{(t+h) mod 12}
```

Initialisation: level = mean of the first year, trend = average monthly
change between year 1 and year 2, seasonal = year 1 minus its mean.
`alpha`, `beta`, `gamma` are chosen by grid search (0.1–0.9 in steps of 0.1)
on a validation year — the combination with the lowest validation RMSE wins.

## Data

Synthetic monthly sales, 10 years (120 months), fixed seed 42:

```
sales = 100 + 2*t + 25*sin(2*pi*t/12) + noise(0, 5)
```

- Months 1–96: training, months 97–108: validation (pick the parameters),
  months 109–120: test (the honest final score, never touched during tuning).

## Results (measured, not assumed)

Grid search picked **alpha = 0.1, beta = 0.1, gamma = 0.3** — the series is
smooth, so slow, trusting updates work best. Validation RMSE: **4.04**.

| Metric | Holt-Winters | Seasonal-naive baseline* |
|--------|-------------|--------------------------|
| Test MAE  | **4.50** | 25.19 |
| Test RMSE | **5.91** | 26.13 |
| Test MAPE | **1.39%** | — |

\* Baseline: "next January = last January". Holt-Winters cuts its RMSE by
**77.4%**. The low MAPE (1.39%) means the average forecast is off by about
one and a half percent — but that is partly because this synthetic series is
well-behaved; real sales data with shocks and promotions would score worse.

Test year, actual vs forecast (sales units):

| Month | Actual | Forecast |
|-------|--------|----------|
| 1  | 320.2 | 310.3 |
| 2  | 321.9 | 328.4 |
| 3  | 343.8 | 341.2 |
| 4  | 348.2 | 346.1 |
| 5  | 342.7 | 344.1 |
| 6  | 331.3 | 340.1 |
| 7  | 328.4 | 327.3 |
| 8  | 314.9 | 316.4 |
| 9  | 311.5 | 307.7 |
| 10 | 309.1 | 306.9 |
| 11 | 322.4 | 309.6 |
| 12 | 324.3 | 322.9 |

## Plots

- `forecast.svg` — observed series, fitted values, and the 12-month forecast
  (green) against the held-out test year.
- `residuals.svg` — forecast error per test month (actual − forecast).

## How to run

```bash
python3 holt_winters.py
```

Requires NumPy and matplotlib only. Prints the chosen parameters, the test
metrics, the baseline comparison, and writes `forecast.svg` and
`residuals.svg`.

## What I learned

- Splitting time series data is different from normal ML: you can never
  shuffle it. Train → validation → test must stay in time order, or you leak
  the future into the past.
- A simple baseline matters: "same month last year" already captures the
  seasonality, so beating it by 77% is a real result, not a vanity metric.
- Smoothing constants are a bias–variance trade-off in disguise: fast
  updates chase noise, slow updates lag behind real change. Grid search on a
  validation year is the honest way to pick them.
