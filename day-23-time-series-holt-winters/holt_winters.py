"""
Day 23 — Time Series Forecasting: Holt-Winters Exponential Smoothing, from scratch.

Forecast monthly sales with the additive Holt-Winters method, implemented in
pure NumPy. No statsmodels, no sklearn.

Data: synthetic monthly sales for 10 years (120 months, seed 42):
    sales = 100 + 2 * t + 25 * sin(2*pi*t/12) + noise(0, 5)
so the series has a clear upward trend and a yearly seasonal cycle.

Method: three smoothing equations track level, trend and seasonality.
    l_t = alpha * (y_t - s_{t-m})            + (1-alpha) * (l_{t-1} + b_{t-1})
    b_t = beta  * (l_t - l_{t-1})            + (1-beta)  * b_{t-1}
    s_t = gamma * (y_t - l_{t-1} - b_{t-1})  + (1-gamma) * s_{t-m}
    forecast h steps ahead: y_hat_{t+h} = l_t + h * b_t + s_{(t+h) mod m}

alpha, beta, gamma are picked by grid search on a validation year, then the
model is judged on a final held-out test year against a seasonal-naive
baseline (forecast = same month last year).

Run:  python3 holt_winters.py
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG_SEED = 42
N_MONTHS = 120          # 10 years of monthly data
PERIOD = 12             # yearly seasonality
TRAIN_END = 96          # first 8 years: fit
VAL_END = 108           # next 1 year: pick alpha/beta/gamma
TEST_END = 120          # last 1 year: final honest test


def make_series(n=N_MONTHS, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    trend = 2.0 * t
    seasonal = 25.0 * np.sin(2 * np.pi * t / PERIOD)
    noise = rng.normal(0.0, 5.0, size=n)
    return 100.0 + trend + seasonal + noise


def init_state(y, m=PERIOD):
    """Level = mean of first season; trend = mean change per month between
    the first two seasons; seasonal = first season minus its mean."""
    level = float(np.mean(y[:m]))
    trend = float((np.mean(y[m:2 * m]) - np.mean(y[:m])) / m)
    seasonal = (y[:m] - level).copy()
    return level, trend, seasonal


def holt_winters_fit(y, alpha, beta, gamma, m=PERIOD):
    """Fit additive Holt-Winters on y; return (fitted, level, trend, seasonal).

    `seasonal` is a length-m array indexed by t % m: the seasonal factor for
    the same month of the year."""
    n = len(y)
    level, trend, seasonal = init_state(y, m)
    fitted = np.full(n, np.nan)
    for t in range(n):
        s_idx = t % m
        if t < m:
            # First season: no seasonal history yet, just record the fit.
            fitted[t] = level + trend + seasonal[s_idx]
            continue
        prev_level = level
        level = alpha * (y[t] - seasonal[s_idx]) + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        seasonal[s_idx] = (gamma * (y[t] - prev_level - trend)
                           + (1 - gamma) * seasonal[s_idx])
        fitted[t] = level + trend + seasonal[s_idx]
    return fitted, level, trend, seasonal


def holt_winters_forecast(y, alpha, beta, gamma, horizon, m=PERIOD):
    """Fit on y, then forecast `horizon` months ahead."""
    _, level, trend, seasonal = holt_winters_fit(y, alpha, beta, gamma, m)
    n = len(y)
    return np.array([level + h * trend + seasonal[(n + h - 1) % m]
                     for h in range(1, horizon + 1)])


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def mape(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.mean(np.abs((a - b) / a)) * 100)


def grid_search(y_train, y_val, m=PERIOD):
    """Search alpha/beta/gamma on a coarse grid, lowest validation RMSE wins."""
    best = None
    grid = np.arange(0.1, 1.0, 0.1)
    for alpha in grid:
        for beta in grid:
            for gamma in grid:
                pred = holt_winters_forecast(y_train, alpha, beta, gamma, len(y_val), m)
                err = rmse(y_val, pred)
                if best is None or err < best[0]:
                    best = (err, float(alpha), float(beta), float(gamma))
    return best  # (val_rmse, alpha, beta, gamma)


def main():
    y = make_series()

    # Fit on the first 96 months, validate on months 97-108, test on 109-120.
    y_train = y[:TRAIN_END]
    y_val = y[TRAIN_END:VAL_END]
    y_test = y[VAL_END:TEST_END]

    val_rmse, alpha, beta, gamma = grid_search(y_train, y_val)
    print(f"Best params (grid search on validation year): "
          f"alpha={alpha:.1f}, beta={beta:.1f}, gamma={gamma:.1f}")
    print(f"Validation RMSE: {val_rmse:.2f}")

    # Refit on train + validation, forecast the test year.
    y_fit = y[:VAL_END]
    test_pred = holt_winters_forecast(y_fit, alpha, beta, gamma, len(y_test))
    fitted, _, _, _ = holt_winters_fit(y_fit, alpha, beta, gamma)

    # Seasonal-naive baseline: forecast = same month last year.
    baseline = y[VAL_END - PERIOD:VAL_END]

    print(f"Test MAE:  {mae(y_test, test_pred):.2f}")
    print(f"Test RMSE: {rmse(y_test, test_pred):.2f}")
    print(f"Test MAPE: {mape(y_test, test_pred):.2f}%")
    print(f"Baseline (seasonal naive) test RMSE: {rmse(y_test, baseline):.2f}")
    print(f"Baseline (seasonal naive) test MAE:  {mae(y_test, baseline):.2f}")
    print(f"Improvement over baseline (RMSE): "
          f"{100 * (1 - rmse(y_test, test_pred) / rmse(y_test, baseline)):.1f}%")
    print("Test actual:   ", np.round(y_test, 1))
    print("Test forecast: ", np.round(test_pred, 1))

    # ---- Plot 1: series, fitted values, and the 12-month forecast ----
    months = np.arange(N_MONTHS)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(months[:VAL_END], y[:VAL_END], label="Observed (train + validation)",
            color="#1f77b4", linewidth=1.2)
    ax.plot(months[:VAL_END], fitted, label="Holt-Winters fitted",
            color="#ff7f0e", linewidth=1.0, linestyle="--")
    ax.plot(months[VAL_END:], y_test, label="Observed (test year)",
            color="#1f77b4", linewidth=1.6)
    ax.plot(months[VAL_END:], test_pred, label="Forecast (test year)",
            color="#2ca02c", linewidth=1.6, marker="o", markersize=4)
    ax.axvspan(VAL_END, TEST_END, color="#2ca02c", alpha=0.07)
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.set_title("Holt-Winters forecast — last 12 months held out")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("forecast.svg")
    plt.close(fig)

    # ---- Plot 2: forecast errors on the test year ----
    errors = y_test - test_pred
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.bar(np.arange(1, 13), errors, color="#9467bd")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Test month (1-12)")
    ax.set_ylabel("Error (actual - forecast)")
    ax.set_title(f"Test-year forecast errors (MAE {mae(y_test, test_pred):.2f}, "
                 f"RMSE {rmse(y_test, test_pred):.2f})")
    fig.tight_layout()
    fig.savefig("residuals.svg")
    plt.close(fig)

    print("Saved forecast.svg and residuals.svg")


if __name__ == "__main__":
    main()
