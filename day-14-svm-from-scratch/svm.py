"""
Day 14 — Support Vector Machine (SVM) from Scratch
====================================================
A linear SVM trained with subgradient descent on the hinge loss.

Idea
----
An SVM finds the hyperplane that separates two classes with the LARGEST
margin. Points closest to the boundary — the support vectors — decide where
the boundary sits; everything else could move and the answer would not change.

Maths (brief)
-------------
Decision function:  f(x) = w . x + b,  predict +1 if f(x) >= 0 else -1.
We minimise the regularised hinge loss:

    L(w, b) = (1/2) * ||w||^2  +  C * sum_i max(0, 1 - y_i * (w . x_i + b))

The first term pushes the margin 2/||w|| wide; the second term (hinge loss)
penalises points on the wrong side of the margin. C trades the two off:
small C = wide margin, tolerates mistakes; large C = fits the data tightly.

Subgradient of the hinge part for one point:
    0                         if y_i * (w . x_i + b) >= 1   (correct & outside margin)
    -y_i * x_i  (for w), -y_i (for b)   otherwise
We average the gradient over the whole training set and step downhill.

Data: two 2-D Gaussian blobs (seed 42), deliberately overlapping a little so
the soft-margin (C) trade-off is visible. 200 points, 80/20 train/test split.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(42)


def make_data(n_per_class=100):
    """Two overlapping Gaussian blobs, labels +1 / -1."""
    mean_pos = np.array([1.5, 1.5])
    mean_neg = np.array([-1.5, -1.5])
    cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    x_pos = RNG.multivariate_normal(mean_pos, cov, size=n_per_class)
    x_neg = RNG.multivariate_normal(mean_neg, cov, size=n_per_class)
    X = np.vstack([x_pos, x_neg])
    y = np.concatenate([np.ones(n_per_class), -np.ones(n_per_class)])
    return X, y


def train_svm(X, y, C=1.0, lr=0.01, epochs=2000):
    """Subgradient descent on the regularised hinge loss."""
    n, d = X.shape
    w = np.zeros(d)
    b = 0.0
    for _ in range(epochs):
        margins = y * (X @ w + b)
        active = margins < 1  # points inside the margin or misclassified
        grad_w = w - C * (X[active].T @ y[active]) / n
        grad_b = -C * y[active].sum() / n
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b


def accuracy(w, b, X, y):
    return float(np.mean(np.sign(X @ w + b) == y))


def main():
    X, y = make_data()
    # Fixed 80/20 split (shuffled with the same seeded RNG).
    idx = RNG.permutation(len(y))
    n_train = int(0.8 * len(y))
    tr, te = idx[:n_train], idx[n_train:]
    X_train, y_train = X[tr], y[tr]
    X_test, y_test = X[te], y[te]

    # --- Main model: C = 1.0 -------------------------------------------
    w, b = train_svm(X_train, y_train, C=1.0)
    train_acc = accuracy(w, b, X_train, y_train)
    test_acc = accuracy(w, b, X_test, y_test)
    margin_width = 2.0 / np.linalg.norm(w)
    # Support vectors: points with y*(w.x+b) <= 1 (on or inside the margin).
    sv_mask = y_train * (X_train @ w + b) <= 1.0 + 1e-9
    n_support = int(sv_mask.sum())

    print(f"w = {np.round(w, 4)}, b = {b:.4f}")
    print(f"Margin width (2/||w||) = {margin_width:.4f}")
    print(f"Support vectors: {n_support} / {len(y_train)} training points")
    print(f"Train accuracy (C=1.0): {train_acc:.4f}")
    print(f"Test accuracy  (C=1.0): {test_acc:.4f}")

    # --- How C changes the trade-off ------------------------------------
    print("\nC sweep (test accuracy):")
    Cs = [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0]
    sweep_train, sweep_test, sweep_margin = [], [], []
    for C in Cs:
        w_c, b_c = train_svm(X_train, y_train, C=C)
        a_tr = accuracy(w_c, b_c, X_train, y_train)
        a_te = accuracy(w_c, b_c, X_test, y_test)
        sweep_train.append(a_tr)
        sweep_test.append(a_te)
        sweep_margin.append(2.0 / np.linalg.norm(w_c))
        print(f"  C={C:>6}: train={a_tr:.4f}  test={a_te:.4f}  margin={2.0 / np.linalg.norm(w_c):.4f}")

    # --- Plot 1: decision boundary + margin + support vectors ----------
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(
        X_train[y_train == 1, 0], X_train[y_train == 1, 1],
        c="#2563eb", s=28, label="Class +1 (train)",
    )
    ax.scatter(
        X_train[y_train == -1, 0], X_train[y_train == -1, 1],
        c="#dc2626", s=28, label="Class -1 (train)",
    )
    ax.scatter(
        X_train[sv_mask, 0], X_train[sv_mask, 1],
        s=110, facecolors="none", edgecolors="#111827", linewidths=1.4,
        label=f"Support vectors ({n_support})",
    )
    x_line = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 100)
    for offset, style, label in [
        (0, "-", "Decision boundary"),
        (1, "--", "Margin (+1)"),
        (-1, "--", "Margin (-1)"),
    ]:
        y_line = (-w[0] * x_line - b + offset) / w[1]
        ax.plot(x_line, y_line, "k", linestyle=style, linewidth=1.6 if offset == 0 else 1.1,
                label=label)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title("Linear SVM from scratch — max-margin boundary (C = 1.0)")
    ax.legend(fontsize=9, loc="upper left")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig("decision_boundary.svg", format="svg")
    plt.close(fig)

    # --- Plot 2: accuracy & margin vs C ---------------------------------
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.semilogx(Cs, sweep_train, "o-", color="#2563eb", label="Train accuracy")
    ax1.semilogx(Cs, sweep_test, "s-", color="#dc2626", label="Test accuracy")
    ax1.set_xlabel("C (regularisation strength)")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.80, 1.02)
    ax1.grid(True, alpha=0.3)
    ax2 = ax1.twinx()
    ax2.semilogx(Cs, sweep_margin, "^-", color="#059669", label="Margin width")
    ax2.set_ylabel("Margin width (2 / ||w||)")
    ax1.set_title("The C trade-off: bigger C fits tighter, margin shrinks")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig("accuracy_vs_c.svg", format="svg")
    plt.close(fig)

    print("\nSaved: decision_boundary.svg, accuracy_vs_c.svg")


if __name__ == "__main__":
    main()
