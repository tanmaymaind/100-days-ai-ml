# Day 29 - Polynomial Regression and Overfitting
# We fit curves of different degrees and check train and test error.
# Only NumPy and Matplotlib are used.

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def true_curve(x):
    # The real pattern in the data. The model does not see this function.
    return np.sin(2 * np.pi * x)


def make_data():
    # Fixed seed, so the result is the same every time we run it.
    np.random.seed(42)

    # Small training set, so a very flexible curve can memorise the noise.
    x_train = np.sort(np.random.rand(30))
    y_train = true_curve(x_train) + np.random.normal(0, 0.15, 30)

    # Bigger test set, made in the same way but never used for fitting.
    x_test = np.sort(np.random.rand(200))
    y_test = true_curve(x_test) + np.random.normal(0, 0.15, 200)

    return x_train, y_train, x_test, y_test


def make_features(x, degree):
    # For degree 3, one row becomes [1, x, x^2, x^3].
    columns = []
    for power in range(degree + 1):
        columns.append(x ** power)
    return np.column_stack(columns)


def fit_model(x, y, degree):
    # Least squares finds the weights with the smallest squared error.
    features = make_features(x, degree)
    weights = np.linalg.lstsq(features, y, rcond=None)[0]
    return weights


def predict(x, weights):
    degree = len(weights) - 1
    features = make_features(x, degree)
    return features @ weights


def mean_squared_error(y_true, y_pred):
    # Average of squared differences. Smaller is better.
    return np.mean((y_true - y_pred) ** 2)


def main():
    x_train, y_train, x_test, y_test = make_data()

    degrees = list(range(1, 16))
    train_errors = []
    test_errors = []

    for degree in degrees:
        weights = fit_model(x_train, y_train, degree)
        train_error = mean_squared_error(y_train, predict(x_train, weights))
        test_error = mean_squared_error(y_test, predict(x_test, weights))
        train_errors.append(train_error)
        test_errors.append(test_error)
        print(f"degree {degree:2d}  train MSE {train_error:.4f}  test MSE {test_error:.4f}")

    # Best degree means the smallest test error.
    best_index = int(np.argmin(test_errors))
    best_degree = degrees[best_index]
    print()
    print("Best degree by test error:", best_degree)
    print("Best test MSE:", round(test_errors[best_index], 4))
    print("Degree 15 train MSE:", round(train_errors[-1], 4))
    print("Degree 15 test MSE:", round(test_errors[-1], 4))

    # Plot 1: a few fitted curves next to the training points.
    x_line = np.linspace(0, 1, 300)
    plt.figure(figsize=(8, 5))
    plt.scatter(x_train, y_train, color="black", label="train points", zorder=5)
    plt.plot(x_line, true_curve(x_line), "--", color="gray", label="true curve")
    for degree in [1, 3, best_degree, 15]:
        weights = fit_model(x_train, y_train, degree)
        plt.plot(x_line, predict(x_line, weights), label=f"degree {degree}")
    plt.ylim(-2.5, 2.5)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Fitted curves for different degrees")
    plt.legend()
    plt.tight_layout()
    plt.savefig("fit_curves.svg")
    plt.close()

    # Plot 2: train error keeps falling, test error goes up after a point.
    plt.figure(figsize=(8, 5))
    plt.plot(degrees, train_errors, marker="o", label="train MSE")
    plt.plot(degrees, test_errors, marker="o", label="test MSE")
    plt.axvline(best_degree, linestyle="--", color="gray", label="best degree")
    plt.xlabel("polynomial degree")
    plt.ylabel("mean squared error")
    plt.title("Train error vs test error")
    plt.legend()
    plt.tight_layout()
    plt.savefig("error_vs_degree.svg")
    plt.close()

    print("Saved fit_curves.svg and error_vs_degree.svg")


if __name__ == "__main__":
    main()
