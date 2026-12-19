# Small checks for Day 31 ridge regression.
# Run: python3 test_ridge.py

import numpy as np
from ridge_regression import make_data, fit_ridge, predict, mse


def main():
    X_train, y_train = make_data(80, seed=42)
    X_test, y_test = make_data(400, seed=7)

    # 1. Bigger lambda should give smaller weights.
    w_small, _, _ = fit_ridge(X_train, y_train, 0.1)
    w_big, _, _ = fit_ridge(X_train, y_train, 100)
    assert np.sum(w_big ** 2) < np.sum(w_small ** 2)
    print("Check 1 passed: bigger lambda gives smaller weights")

    # 2. A very big lambda should give worse test error than lambda = 1.
    w1, xm1, ym1 = fit_ridge(X_train, y_train, 1)
    w2, xm2, ym2 = fit_ridge(X_train, y_train, 1000)
    err1 = mse(y_test, predict(X_test, w1, xm1, ym1))
    err2 = mse(y_test, predict(X_test, w2, xm2, ym2))
    assert err2 > err1
    print("Check 2 passed: too much penalty hurts test error")

    # 3. Prediction shape should match the number of test rows.
    pred = predict(X_test, w1, xm1, ym1)
    assert pred.shape == (400,)
    print("Check 3 passed: prediction shape is correct")

    print("All checks passed.")


if __name__ == "__main__":
    main()
