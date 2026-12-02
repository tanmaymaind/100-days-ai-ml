"""
Day 16 — Gradient Boosting Regressor from Scratch (NumPy + matplotlib)

Boosting builds a strong model out of many weak ones. Instead of growing
one big tree (Day 8) or averaging many independent trees (Day 11, random
forest), gradient boosting grows trees *sequentially*: each new tree is
trained to predict the *residual errors* of everything built so far, and
its contribution is shrunk by a learning rate.

Data: y = sin(2*pi*x) + 0.3*x + noise, a smooth non-linear curve a single
shallow tree can only approximate in steps.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)


# ---------------------------------------------------------------- data
def make_data(n=300):
    x = rng.uniform(0, 1, n)
    y = np.sin(2 * np.pi * x) + 0.3 * x + rng.normal(0, 0.15, n)
    return x.reshape(-1, 1), y


# ------------------------------------------------- tiny regression tree
class Node:
    __slots__ = ("feature", "threshold", "left", "right", "value")

    def __init__(self, value=None, feature=None, threshold=None, left=None, right=None):
        self.value = value          # leaf prediction (mean of y)
        self.feature = feature      # split feature index
        self.threshold = threshold  # split threshold
        self.left = left
        self.right = right


def best_split(X, y, min_samples_leaf=5):
    """Find the (feature, threshold) minimising weighted child MSE."""
    n, d = X.shape
    best = (np.inf, None, None)  # (sse, feature, threshold)
    for f in range(d):
        order = np.argsort(X[:, f])
        xs, ys = X[order, f], y[order]
        # candidate thresholds: midpoints between consecutive distinct x
        for i in range(min_samples_leaf, n - min_samples_leaf):
            if xs[i] == xs[i - 1]:
                continue
            left, right = ys[:i], ys[i:]
            sse = (left - left.mean()).dot(left - left.mean()) + (
                (right - right.mean()).dot(right - right.mean())
            )
            if sse < best[0]:
                best = (sse, f, (xs[i] + xs[i - 1]) / 2)
    return best


def build_tree(X, y, depth, max_depth, min_samples_leaf=5):
    if depth == max_depth or len(y) <= 2 * min_samples_leaf:
        return Node(value=float(y.mean()))
    sse, f, t = best_split(X, y, min_samples_leaf)
    if f is None:
        return Node(value=float(y.mean()))
    mask = X[:, f] <= t
    return Node(
        feature=f,
        threshold=t,
        left=build_tree(X[mask], y[mask], depth + 1, max_depth, min_samples_leaf),
        right=build_tree(X[~mask], y[~mask], depth + 1, max_depth, min_samples_leaf),
    )


def tree_predict(node, X):
    out = np.empty(len(X))
    for i, row in enumerate(X):
        cur = node
        while cur.value is None:
            cur = cur.left if row[cur.feature] <= cur.threshold else cur.right
        out[i] = cur.value
    return out


# ------------------------------------------------------- gradient boost
class GradientBoostingRegressor:
    """Squared-loss gradient boosting with regression trees."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.init_pred = 0.0

    def fit(self, X, y):
        # stage 0: predict the mean (minimises squared loss)
        self.init_pred = float(y.mean())
        pred = np.full(len(y), self.init_pred)
        for _ in range(self.n_estimators):
            # squared loss gradient: residual = y - pred
            residual = y - pred
            tree = build_tree(X, residual, 0, self.max_depth)
            pred = pred + self.learning_rate * tree_predict(tree, X)
            self.trees.append(tree)
        return self

    def predict(self, X):
        pred = np.full(len(X), self.init_pred)
        for tree in self.trees:
            pred = pred + self.learning_rate * tree_predict(tree, X)
        return pred

    def staged_predict(self, X):
        """Predictions after each tree — for the learning curve."""
        pred = np.full(len(X), self.init_pred)
        for tree in self.trees:
            pred = pred + self.learning_rate * tree_predict(tree, X)
            yield pred.copy()


def mse(a, b):
    return float(np.mean((a - b) ** 2))


def main():
    X, y = make_data(300)
    split = int(0.8 * len(X))
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    # --- baselines: mean, single depth-2 tree, and the full booster
    mean_pred = np.full(len(y_test), y_train.mean())
    tree = build_tree(X_train, y_train, 0, 2)
    tree_pred = tree_predict(tree, X_test)
    print(f"Baseline (predict the mean) test MSE : {mse(mean_pred, y_test):.4f}")
    print(f"Single depth-2 tree        test MSE : {mse(tree_pred, y_test):.4f}")

    # --- the booster, and its learning curve
    gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=2)
    gb.fit(X_train, y_train)
    train_mses, test_mses = [], []
    for p_tr, p_te in zip(gb.staged_predict(X_train), gb.staged_predict(X_test)):
        train_mses.append(mse(p_tr, y_train))
        test_mses.append(mse(p_te, y_test))
    print(f"Boosted (100 trees, lr=0.1) test MSE: {test_mses[-1]:.4f}")
    print(f"Boosted (100 trees, lr=0.1) train MSE: {train_mses[-1]:.4f}")
    print(f"Test MSE after   1 tree: {test_mses[0]:.4f}")
    print(f"Test MSE after  10 trees: {test_mses[9]:.4f}")
    print(f"Test MSE after  50 trees: {test_mses[49]:.4f}")

    # --- learning rate matters: same trees, different shrinkage
    for lr in (0.01, 0.05, 0.1, 0.3, 1.0):
        m = GradientBoostingRegressor(n_estimators=100, learning_rate=lr, max_depth=2)
        m.fit(X_train, y_train)
        print(f"lr={lr:<4} test MSE: {mse(m.predict(X_test), y_test):.4f}")

    # --- plot 1: the fit (truth vs booster vs single tree)
    xs = np.linspace(0, 1, 200).reshape(-1, 1)
    truth = np.sin(2 * np.pi * xs.ravel()) + 0.3 * xs.ravel()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(X_train.ravel(), y_train, s=14, alpha=0.5, label="train points")
    ax.plot(xs, truth, "k--", label="true curve")
    ax.plot(xs, tree_predict(tree, xs), label="single depth-2 tree")
    ax.plot(xs, gb.predict(xs), label="boosted, 100 trees")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Gradient boosting: many shallow trees trace the curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig("fit.svg")
    plt.close(fig)

    # --- plot 2: learning curve (MSE vs number of trees)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(1, 101), train_mses, label="train MSE")
    ax.plot(range(1, 101), test_mses, label="test MSE")
    ax.set_xlabel("number of trees")
    ax.set_ylabel("MSE")
    ax.set_title("Boosting learning curve: test error falls, then flattens")
    ax.legend()
    fig.tight_layout()
    fig.savefig("learning_curve.svg")
    plt.close(fig)

    print("Saved fit.svg and learning_curve.svg")


if __name__ == "__main__":
    main()
