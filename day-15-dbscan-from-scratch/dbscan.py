"""
Day 15 — DBSCAN Clustering from Scratch
=======================================
Density-Based Spatial Clustering of Applications with Noise, implemented
with NumPy only — no scikit-learn.

Idea
----
K-Means (Day 2) assumes clusters are round blobs and forces every point
into a cluster. DBSCAN instead asks a local question: "is this point in a
dense neighbourhood?" Points in dense regions grow into clusters of ANY
shape; points in sparse regions are labelled noise and left alone. That
makes it the right tool for crescents, rings and messy real data — and it
finds the number of clusters by itself instead of being told k.

Maths (brief)
-------------
Fix two knobs: eps (neighbourhood radius) and min_samples (density
threshold). For a point p, N_eps(p) = points within distance eps.

* core point:      |N_eps(p)| >= min_samples
* border point:    not core, but within eps of a core point
* noise point:     neither — no dense neighbourhood nearby

A cluster is all points "density-reachable" from a core point: start at an
unvisited core point, pull in every point within eps, and keep expanding
from each new core point reached (a breadth-first walk through the
neighbourhood graph). Border points join the cluster that reaches them
first; noise stays unassigned (label -1).

Silhouette score (to judge the result): for point i, a(i) = mean distance
to points in its own cluster, b(i) = smallest mean distance to any other
cluster; s(i) = (b - a) / max(a, b). Near +1 = well clustered, near 0 =
on a border, negative = probably in the wrong cluster. Noise points are
excluded from the score.

Data: two moons (300 points, seed 42) + 20 uniform background points, so
there is genuine noise to find. K-Means with k=2 cannot split moons
cleanly — DBSCAN can.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(42)
EPS = 0.15
MIN_SAMPLES = 5


def make_two_moons(n=300, noise=0.05):
    """Two interleaving crescents, the classic non-blob test case."""
    n1 = n // 2
    n2 = n - n1
    t1 = RNG.uniform(0, np.pi, n1)
    moon1 = np.c_[np.cos(t1), np.sin(t1)]
    t2 = RNG.uniform(0, np.pi, n2)
    moon2 = np.c_[1 - np.cos(t2), 1 - np.sin(t2) - 0.5]
    X = np.vstack([moon1, moon2])
    X += RNG.normal(0, noise, X.shape)
    return X


def dbscan(X, eps, min_samples):
    """Return (labels, n_clusters, n_noise). Label -1 = noise."""
    n = len(X)
    # Pairwise Euclidean distances (n is small, so the full matrix is fine).
    diff = X[:, None, :] - X[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    neighbours = [np.where(dist[i] <= eps)[0] for i in range(n)]
    is_core = np.array([len(nb) >= min_samples for nb in neighbours])

    labels = np.full(n, -1, dtype=int)
    cluster_id = 0
    for i in range(n):
        if labels[i] != -1 or not is_core[i]:
            continue
        # Breadth-first expansion from core point i.
        labels[i] = cluster_id
        stack = list(neighbours[i])
        while stack:
            j = stack.pop()
            if labels[j] != -1:
                continue
            labels[j] = cluster_id
            if is_core[j]:
                stack.extend(neighbours[j])
        cluster_id += 1
    return labels, cluster_id, int((labels == -1).sum())


def silhouette_score(X, labels):
    """Mean silhouette over clustered points only (noise excluded)."""
    mask = labels != -1
    Xc, lc = X[mask], labels[mask]
    diff = Xc[:, None, :] - Xc[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    scores = []
    for i in range(len(Xc)):
        same = lc == lc[i]
        same[i] = False
        a = dist[i][same].mean()
        b = min(
            dist[i][lc == c].mean()
            for c in np.unique(lc)
            if c != lc[i]
        )
        scores.append((b - a) / max(a, b))
    return float(np.mean(scores))


def main():
    X = make_two_moons()
    # Sprinkle uniform background points: genuine noise for DBSCAN to find.
    background = RNG.uniform([-0.5, -1.2], [1.8, 1.2], size=(20, 2))
    X = np.vstack([X, background])
    print(f"Dataset: {len(X)} points (300 two-moons + 20 uniform background)")

    labels, n_clusters, n_noise = dbscan(X, EPS, MIN_SAMPLES)
    sil = silhouette_score(X, labels)
    sizes = [int((labels == c).sum()) for c in range(n_clusters)]
    print(f"eps={EPS}, min_samples={MIN_SAMPLES}")
    print(f"Clusters found: {n_clusters}  (sizes {sizes})")
    print(f"Noise points:   {n_noise}")
    print(f"Silhouette:     {sil:.4f}")

    # --- Plot 1: the clusters (noise as black crosses) ---
    fig, ax = plt.subplots(figsize=(7, 5))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    for c in range(n_clusters):
        pts = X[labels == c]
        ax.scatter(pts[:, 0], pts[:, 1], s=28, c=palette[c % len(palette)],
                   label=f"Cluster {c} (n={len(pts)})", edgecolor="white",
                   linewidth=0.4)
    noise = X[labels == -1]
    ax.scatter(noise[:, 0], noise[:, 1], s=42, c="black", marker="x",
               label=f"Noise (n={len(noise)})")
    ax.set_title(f"DBSCAN on two moons (eps={EPS}, min_samples={MIN_SAMPLES})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig("clusters.svg")
    plt.close(fig)

    # --- Plot 2: how the answer depends on eps ---
    eps_values = np.arange(0.05, 0.41, 0.025)
    n_cl, n_no = [], []
    for eps in eps_values:
        _, k, nz = dbscan(X, eps, MIN_SAMPLES)
        n_cl.append(k)
        n_no.append(nz)
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.plot(eps_values, n_cl, "o-", color="#1f77b4", label="clusters found")
    ax1.axvline(EPS, color="grey", linestyle="--", label=f"chosen eps={EPS}")
    ax1.set_xlabel("eps")
    ax1.set_ylabel("clusters found", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(eps_values, n_no, "s-", color="#d62728", label="noise points")
    ax2.set_ylabel("noise points", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax1.set_title("DBSCAN sensitivity to eps (min_samples=5)")
    fig.tight_layout()
    fig.savefig("eps_sensitivity.svg")
    plt.close(fig)
    print("eps sweep (eps -> clusters, noise):")
    for eps, k, nz in zip(eps_values, n_cl, n_no):
        print(f"  eps={eps:.3f}: {k} clusters, {nz} noise")


if __name__ == "__main__":
    main()
