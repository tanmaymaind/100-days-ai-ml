"""
Day 21 — Gaussian Mixture Model from Scratch (NumPy only).

Fits a mixture of K Gaussians to 2-D data with the Expectation-Maximisation
(EM) algorithm. No sklearn — the E-step (responsibilities), the M-step
(weighted means / covariances / mixing weights) and the log-likelihood are
all written by hand.

Run:  python3 gmm.py        (NumPy + matplotlib only)
Outputs: clusters.svg, loglikelihood.svg
"""

import itertools

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

SEED = 21
K = 3          # number of mixture components
N_PER = 100    # points per true component
REG = 1e-6     # covariance regularisation (keeps matrices invertible)
MAX_ITERS = 100
TOL = 1e-6     # stop when log-likelihood improves by less than this


def make_data(seed=SEED):
    """Three overlapping 2-D Gaussian blobs, fixed seed."""
    rng = np.random.default_rng(seed)
    true_means = np.array([[0.0, 0.0], [4.5, 1.0], [2.0, 4.5]])
    true_covs = np.array([
        [[1.0, 0.6], [0.6, 1.0]],
        [[1.2, -0.5], [-0.5, 0.8]],
        [[0.7, 0.0], [0.0, 1.3]],
    ])
    true_weights = np.array([0.4, 0.35, 0.25])
    counts = rng.multinomial(N_PER * K, true_weights)
    xs, ys = [], []
    for k in range(K):
        xs.append(rng.multivariate_normal(true_means[k], true_covs[k], counts[k]))
        ys += [k] * counts[k]
    X = np.vstack(xs)
    y = np.array(ys)
    # Shuffle so the point order carries no information.
    perm = rng.permutation(len(X))
    return X[perm], y[perm], true_means, true_covs, true_weights


def log_gaussian(X, mean, cov):
    """Log pdf of a multivariate Gaussian for every row of X."""
    d = X.shape[1]
    sign, logdet = np.linalg.slogdet(cov)
    assert sign > 0, "covariance must be positive definite"
    inv = np.linalg.inv(cov)
    diff = X - mean
    maha = np.einsum("ij,jk,ik->i", diff, inv, diff)
    return -0.5 * (d * np.log(2 * np.pi) + logdet + maha)


def fit_gmm(X, k=K, seed=SEED, max_iters=MAX_ITERS, tol=TOL):
    """EM for a Gaussian mixture with full covariances.

    Returns (weights, means, covs, responsibilities, log-likelihood history).
    """
    rng = np.random.default_rng(seed + 1)
    n, d = X.shape
    # Initialise means from k random data points, covariances from the data.
    means = X[rng.choice(n, size=k, replace=False)]
    covs = np.array([np.cov(X.T) + REG * np.eye(d) for _ in range(k)])
    weights = np.full(k, 1.0 / k)
    loglik_history = []

    for it in range(max_iters):
        # ---- E-step: responsibilities r[n, k] ----
        log_resp = np.column_stack(
            [np.log(weights[j]) + log_gaussian(X, means[j], covs[j])
             for j in range(k)]
        )
        # Log-likelihood via the log-sum-exp trick (stable).
        m = log_resp.max(axis=1, keepdims=True)
        loglik = float(np.sum(m[:, 0] + np.log(np.sum(np.exp(log_resp - m), axis=1))))
        loglik_history.append(loglik)
        resp = np.exp(log_resp - m)
        resp /= resp.sum(axis=1, keepdims=True)

        # ---- M-step: weighted statistics ----
        Nk = resp.sum(axis=0)
        weights = Nk / n
        means = (resp.T @ X) / Nk[:, None]
        for j in range(k):
            diff = X - means[j]
            covs[j] = (resp[:, j, None] * diff).T @ diff / Nk[j]
            covs[j] += REG * np.eye(d)

        if it > 0 and abs(loglik_history[-1] - loglik_history[-2]) < tol:
            break

    return weights, means, covs, resp, loglik_history


def best_label_accuracy(y_true, y_pred, k=K):
    """Clustering accuracy under the best permutation of predicted labels."""
    best = 0.0
    for perm in itertools.permutations(range(k)):
        mapped = np.array([perm[label] for label in y_pred])
        best = max(best, np.mean(mapped == y_true))
    return best


def plot_clusters(X, y_pred, means, covs, true_means, path="clusters.svg"):
    fig, ax = plt.subplots(figsize=(7, 6))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for j in range(K):
        pts = X[y_pred == j]
        ax.scatter(pts[:, 0], pts[:, 1], s=18, c=colors[j], alpha=0.7,
                   label=f"Component {j + 1}")
        # 2-sigma ellipse from the fitted covariance.
        vals, vecs = np.linalg.eigh(covs[j])
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        width, height = 4 * np.sqrt(vals)  # 2 sigma in each direction
        ax.add_patch(Ellipse(means[j], width, height, angle=angle,
                             fill=False, ec=colors[j], lw=2))
    ax.scatter(true_means[:, 0], true_means[:, 1], marker="x", s=120,
               c="black", lw=2, label="True centres")
    ax.set_title("GMM (EM) — soft clusters with 2-sigma ellipses")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend()
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_loglik(history, path="loglikelihood.svg"):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(history) + 1), history, marker="o", ms=4)
    ax.set_title("EM log-likelihood vs iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Log-likelihood")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    X, y_true, true_means, true_covs, true_weights = make_data()
    weights, means, covs, resp, history = fit_gmm(X)

    y_pred = resp.argmax(axis=1)
    acc = best_label_accuracy(y_true, y_pred)
    hard = np.mean(resp.max(axis=1))  # mean confidence of the assignment

    print(f"n = {len(X)}, K = {K}, EM iterations = {len(history)}")
    print(f"initial log-likelihood = {history[0]:.2f}")
    print(f"final   log-likelihood = {history[-1]:.2f}")
    print(f"clustering accuracy (best label permutation) = {acc:.4f}")
    print(f"mean max-responsibility (assignment confidence) = {hard:.4f}")
    print("fitted weights :", np.round(weights, 4), " true:", true_weights)
    print("fitted means   :\n", np.round(means, 4))
    print("true means     :\n", true_means)
    print("fitted covs[0] :\n", np.round(covs[0], 4))
    print("true covs[0]   :\n", true_covs[0])

    plot_clusters(X, y_pred, means, covs, true_means)
    plot_loglik(history)
    print("saved clusters.svg, loglikelihood.svg")


if __name__ == "__main__":
    main()
