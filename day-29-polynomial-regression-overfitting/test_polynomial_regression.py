# Small checks for Day 29. Run: python3 test_polynomial_regression.py

import numpy as np

from polynomial_regression import fit_model, make_data, make_features, predict


def test_features_shape():
    x = np.array([0.0, 0.5, 1.0])
    features = make_features(x, 3)
    assert features.shape == (3, 4)
    assert features[1, 2] == 0.25  # 0.5 squared


def test_straight_line_fit():
    # y = 1 + 2x exactly, so degree 1 should find weights [1, 2].
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 3.0, 5.0, 7.0])
    weights = fit_model(x, y, 1)
    assert np.allclose(weights, [1.0, 2.0], atol=1e-8)
    assert np.allclose(predict(x, weights), y, atol=1e-8)


def test_data_sizes():
    x_train, y_train, x_test, y_test = make_data()
    assert len(x_train) == 30
    assert len(x_test) == 200


if __name__ == "__main__":
    test_features_shape()
    test_straight_line_fit()
    test_data_sizes()
    print("All checks passed.")
