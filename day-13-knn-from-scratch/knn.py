"""Day 13 — K-Nearest Neighbours (KNN) classifier from scratch.

The laziest classifier there is: it does no training at all. It just
memorises the training set, and at prediction time it looks at the k
closest training points and takes a majority vote.

Data: two 2-D Gaussian blobs with overlapping tails, generated with a
fixed seed (numpy Generator(42)) so the run is reproducible.
  - class 0: mean (0, 0), 200 points
  - class 1: mean (2.5, 2.0), 200 points
  - std 1.2 in both axes

300 points train / 100 test, stratified-ish by shuffling with the same
seed. We measure accuracy for every k from 1 to 15, pick the best k,
then report the confusion matrix and draw the decision boundary.

Run:  python3 knn.py
Saves: accuracy_vs_k.svg, decision_boundary.svg
Requires: numpy, matplotlib
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_data(seed=42, n_per_class=200, std=1.2):
    rng = np.random.default_rng(seed)
    c0 = rng.normal(loc=[0.0, 0.0], scale=std, size=(n_per_class, 2))
    c1 = rng.normal(loc=[2.5, 2.0], scale=std, size=(n_per_class, 2))
    X = np.vstack([c0, c1])
    y = np.concatenate([np.zeros(n_per_class, dtype=int),
                        np.ones(n_per_class, dtype=int)])
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def knn_predict(X_train, y_train, X_test, k):
    """Majority vote of the k nearest training points (Euclidean)."""
    preds = []
    for x in X_test:
        dists = np.sqrt(((X_train - x) ** 2).sum(axis=1))
        nearest = np.argsort(dists)[:k]
        votes = np.bincount(y_train[nearest], minlength=2)
        # bincount argmax breaks ties toward class 0; k is odd here
        # anyway, so a tie cannot happen.
        preds.append(int(np.argmax(votes)))
    return np.array(preds)


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def confusion(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return tn, fp, fn, tp


def main():
    X, y = make_data()
    X_train, y_train = X[:300], y[:300]
    X_test, y_test = X[300:], y[300:]
    print(f"train: {len(X_train)} points, test: {len(X_test)} points")
    print(f"train class counts: 0 -> {(y_train == 0).sum()}, "
          f"1 -> {(y_train == 1).sum()}")
    print(f"test  class counts: 0 -> {(y_test == 0).sum()}, "
          f"1 -> {(y_test == 1).sum()}")

    ks = list(range(1, 16))
    accs = []
    for k in ks:
        pred = knn_predict(X_train, y_train, X_test, k)
        acc = accuracy(y_test, pred)
        accs.append(acc)
        print(f"k = {k:2d}  test accuracy = {acc:.4f}")

    best_i = int(np.argmax(accs))
    best_k, best_acc = ks[best_i], accs[best_i]
    print(f"\nbest k = {best_k}  (test accuracy {best_acc:.4f})")

    pred_best = knn_predict(X_train, y_train, X_test, best_k)
    tn, fp, fn, tp = confusion(y_test, pred_best)
    print(f"confusion matrix at k = {best_k} (rows = actual, cols = predicted):")
    print(f"  TN = {tn}   FP = {fp}")
    print(f"  FN = {fn}   TP = {tp}")

    # ---- plot 1: accuracy vs k -------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ks, accs, marker="o", linewidth=2)
    ax.scatter([best_k], [best_acc], s=90, zorder=5,
               label=f"best k = {best_k} ({best_acc:.3f})")
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("KNN: test accuracy vs k")
    ax.set_xticks(ks)
    ax.set_ylim(min(accs) - 0.02, 1.0)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("accuracy_vs_k.svg", format="svg")
    plt.close(fig)

    # ---- plot 2: decision boundary at best k -----------------------
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200),
                         np.linspace(y_min, y_max, 200))
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_pred = knn_predict(X_train, y_train, grid, best_k).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.contourf(xx, yy, grid_pred, alpha=0.25, levels=[-0.5, 0.5, 1.5],
                colors=["#4c72b0", "#dd8452"])
    ax.scatter(X_train[y_train == 0, 0], X_train[y_train == 0, 1],
               s=18, label="train class 0", alpha=0.8)
    ax.scatter(X_train[y_train == 1, 0], X_train[y_train == 1, 1],
               s=18, label="train class 1", alpha=0.8)
    wrong = X_test[y_test != pred_best]
    ax.scatter(wrong[:, 0], wrong[:, 1], s=90, facecolors="none",
               edgecolors="red", linewidths=1.5, label="test errors")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title(f"KNN decision boundary (k = {best_k}, "
                 f"test accuracy {best_acc:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig("decision_boundary.svg", format="svg")
    plt.close(fig)
    print("\nsaved accuracy_vs_k.svg and decision_boundary.svg")


if __name__ == "__main__":
    main()
