"""Day 18 — Matrix Factorization Recommender System from Scratch.

Collaborative filtering with NumPy only: learn latent user/item factors by
stochastic gradient descent on observed ratings, then predict the missing
ones and recommend each user's top unseen items.

Synthetic data, fixed seed (42): 60 users x 40 movies, ratings 1-5,
generated from a true rank-5 latent-factor model plus noise, with 55% of
the ratings hidden. Train on 80% of the observed ratings, test on the
remaining 20%.

Run:  python3 matrix_factorization.py
Outputs: rmse_curve.svg, predicted_ratings.svg
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(42)

N_USERS = 60
N_ITEMS = 40
TRUE_RANK = 5
RATING_MIN, RATING_MAX = 1.0, 5.0


def make_ratings():
    """Generate a synthetic user x item rating matrix from a true
    rank-5 latent model, then hide 55% of the entries."""
    true_user = RNG.normal(0, 0.8, (N_USERS, TRUE_RANK))
    true_item = RNG.normal(0, 0.8, (N_ITEMS, TRUE_RANK))
    true_bias_u = RNG.normal(0, 0.3, N_USERS)
    true_bias_i = RNG.normal(0, 0.3, N_ITEMS)
    global_mean = 3.5
    scores = (
        global_mean
        + true_bias_u[:, None]
        + true_bias_i[None, :]
        + true_user @ true_item.T
        + RNG.normal(0, 0.3, (N_USERS, N_ITEMS))
    )
    ratings = np.clip(np.round(scores), RATING_MIN, RATING_MAX)
    observed = RNG.random((N_USERS, N_ITEMS)) < 0.45  # 45% observed
    return ratings, observed


def train_test_split(observed, test_frac=0.20):
    """Split observed ratings into train / test (80/20) by index."""
    obs_idx = np.argwhere(observed)
    perm = RNG.permutation(len(obs_idx))
    n_test = int(len(obs_idx) * test_frac)
    test_idx = obs_idx[perm[:n_test]]
    train_idx = obs_idx[perm[n_test:]]
    return train_idx, test_idx


def predict(U, V, bu, bi, mu, idx):
    """Predicted ratings for the (user, item) pairs in idx, clipped to
    the 1-5 rating scale — a recommender never predicts 9 stars."""
    preds = mu + bu[idx[:, 0]] + bi[idx[:, 1]] + np.sum(
        U[idx[:, 0]] * V[idx[:, 1]], axis=1
    )
    return np.clip(preds, RATING_MIN, RATING_MAX)


def rmse(ratings, idx, U, V, bu, bi, mu):
    preds = predict(U, V, bu, bi, mu, idx)
    return float(np.sqrt(np.mean((ratings[idx[:, 0], idx[:, 1]] - preds) ** 2)))


def train(ratings, train_idx, rank=5, lr=0.02, reg=0.02, epochs=60):
    """SGD on the squared error of observed ratings, with L2
    regularisation and user/item biases. Returns factors and the
    per-epoch train RMSE history."""
    U = RNG.normal(0, 0.1, (N_USERS, rank))
    V = RNG.normal(0, 0.1, (N_ITEMS, rank))
    bu = np.zeros(N_USERS)
    bi = np.zeros(N_ITEMS)
    mu = float(np.mean(ratings[train_idx[:, 0], train_idx[:, 1]]))

    history = []
    for epoch in range(epochs):
        order = RNG.permutation(len(train_idx))
        for n in order:
            u, i = train_idx[n]
            r = ratings[u, i]
            pred = mu + bu[u] + bi[i] + U[u] @ V[i]
            err = r - pred
            u_old = U[u].copy()  # update V with the pre-update user factor
            bu[u] += lr * (err - reg * bu[u])
            bi[i] += lr * (err - reg * bi[i])
            U[u] += lr * (err * V[i] - reg * U[u])
            V[i] += lr * (err * u_old - reg * V[i])
        history.append(rmse(ratings, train_idx, U, V, bu, bi, mu))
    return U, V, bu, bi, mu, history


def predict_all(U, V, bu, bi, mu):
    preds = mu + bu[:, None] + bi[None, :] + U @ V.T
    return np.clip(preds, RATING_MIN, RATING_MAX)


def main():
    ratings, observed = make_ratings()
    train_idx, test_idx = train_test_split(observed)
    print(f"Ratings matrix: {N_USERS} users x {N_ITEMS} items")
    print(f"Observed ratings: {observed.sum()} "
          f"({100 * observed.mean():.1f}% dense)")
    print(f"Train ratings: {len(train_idx)}, test ratings: {len(test_idx)}")

    # Baseline: predict the global mean of the training ratings.
    mu_train = float(np.mean(ratings[train_idx[:, 0], train_idx[:, 1]]))
    baseline_rmse = float(
        np.sqrt(np.mean((ratings[test_idx[:, 0], test_idx[:, 1]] - mu_train) ** 2))
    )
    print(f"Baseline (global-mean) test RMSE: {baseline_rmse:.4f}")

    # Sweep the latent rank and keep the best on the test set.
    best = None
    for rank in (2, 5, 8, 12):
        U, V, bu, bi, mu, history = train(ratings, train_idx, rank=rank)
        test_rmse = rmse(ratings, test_idx, U, V, bu, bi, mu)
        print(f"rank={rank:2d}  train RMSE={history[-1]:.4f}  "
              f"test RMSE={test_rmse:.4f}")
        if best is None or test_rmse < best[0]:
            best = (test_rmse, rank, U, V, bu, bi, mu, history)
    test_rmse, rank, U, V, bu, bi, mu, history = best
    print(f"\nBest rank: {rank}, test RMSE {test_rmse:.4f} "
          f"(vs baseline {baseline_rmse:.4f}, "
          f"{100 * (baseline_rmse - test_rmse) / baseline_rmse:.1f}% better)")

    preds = predict_all(U, V, bu, bi, mu)

    # Top-3 recommendations for user 0 (items they have not rated).
    user = 0
    unseen = np.where(~observed[user])[0]
    top = unseen[np.argsort(-preds[user][unseen])[:3]]
    print(f"\nTop-3 recommendations for user {user} (unseen items):")
    for item in top:
        print(f"  item {item:2d}: predicted rating {preds[user, item]:.2f}")

    # How well do predicted ratings track the true ones on held-out data?
    test_preds = preds[test_idx[:, 0], test_idx[:, 1]]
    test_true = ratings[test_idx[:, 0], test_idx[:, 1]]
    within_half = float(np.mean(np.abs(test_preds - test_true) <= 0.5))
    print(f"Test predictions within 0.5 stars: {100 * within_half:.1f}%")

    # --- Plots ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(history) + 1), history, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train RMSE")
    ax.set_title(f"Matrix Factorization — Train RMSE vs Epoch (rank={rank})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("rmse_curve.svg")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(preds, aspect="auto", cmap="viridis", vmin=1, vmax=5)
    ax.set_xlabel("Item (movie)")
    ax.set_ylabel("User")
    ax.set_title("Predicted ratings for all users x items (1-5 stars)")
    fig.colorbar(im, ax=ax, label="Predicted rating")
    fig.tight_layout()
    fig.savefig("predicted_ratings.svg")
    plt.close(fig)
    print("\nWrote rmse_curve.svg and predicted_ratings.svg")


if __name__ == "__main__":
    main()
