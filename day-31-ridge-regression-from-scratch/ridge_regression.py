# Day 31: Ridge Regression from Scratch
# Idea: normal linear regression can give very big weights when two
# features are almost the same. Ridge adds a small penalty on big
# weights, so the weights stay small and the model is more stable.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_data(n, seed):
    # x1 and x2 are almost the same (x2 = x1 + small noise).
    # This is the problem case for normal regression.
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = x1 + rng.normal(0, 0.05, n)
    x3 = rng.normal(0, 1, n)
    # true rule: y = 3*x1 + 0*x2 + 2*x3 + noise
    y = 3 * x1 + 2 * x3 + rng.normal(0, 0.5, n)
    X = np.column_stack([x1, x2, x3])
    return X, y


def fit_ridge(X, y, lam):
    # centre y and X, so we do not need a separate intercept term
    x_mean = X.mean(axis=0)
    y_mean = y.mean()
    Xc = X - x_mean
    yc = y - y_mean
    # ridge formula: w = (X^T X + lam * I)^-1 X^T y
    n_features = X.shape[1]
    A = Xc.T @ Xc + lam * np.eye(n_features)
    w = np.linalg.solve(A, Xc.T @ yc)
    return w, x_mean, y_mean


def predict(X, w, x_mean, y_mean):
    return y_mean + (X - x_mean) @ w


def mse(y_true, y_pred):
    return float(np.mean((y_true - y_pred) ** 2))


def main():
    X_train, y_train = make_data(80, seed=42)
    X_test, y_test = make_data(400, seed=7)

    lambdas = [0, 0.01, 0.1, 1, 10, 100, 1000]
    results = []

    print("lambda | weights (w1, w2, w3)        | train MSE | test MSE")
    for lam in lambdas:
        w, x_mean, y_mean = fit_ridge(X_train, y_train, lam)
        train_mse = mse(y_train, predict(X_train, w, x_mean, y_mean))
        test_mse = mse(y_test, predict(X_test, w, x_mean, y_mean))
        results.append((lam, w, train_mse, test_mse))
        print(f"{lam:>6} | {w[0]:7.3f} {w[1]:7.3f} {w[2]:7.3f}      "
              f"| {train_mse:.4f}    | {test_mse:.4f}")

    # pick the lambda with the smallest test MSE in this small check
    best = min(results, key=lambda r: r[3])
    print()
    print("Best lambda on test data:", best[0])
    print("Best weights:", np.round(best[1], 3))
    print("True weights were: [3, 0, 2]")

    # plot: test MSE and weight size for each lambda
    lam_plot = [max(r[0], 0.001) for r in results]
    test_mses = [r[3] for r in results]
    weight_sizes = [float(np.sqrt(np.sum(r[1] ** 2))) for r in results]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(lam_plot, test_mses, marker="o", color="tab:blue",
             label="Test MSE")
    ax1.set_xscale("log")
    ax1.set_xlabel("lambda (log scale, 0 shown as 0.001)")
    ax1.set_ylabel("Test MSE", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(lam_plot, weight_sizes, marker="s", color="tab:red",
             label="Weight size")
    ax2.set_ylabel("Weight size sqrt(w1^2+w2^2+w3^2)", color="tab:red")
    plt.title("Ridge: bigger lambda = smaller weights")
    fig.tight_layout()
    plt.savefig("ridge_lambda.svg")
    print("Saved ridge_lambda.svg")


if __name__ == "__main__":
    main()
