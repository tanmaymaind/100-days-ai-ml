"""Day 24 — PageRank from Scratch (NumPy only)

PageRank is the algorithm that made Google famous. The idea is simple:
a page is important if important pages link to it. That circular
definition becomes a linear-algebra problem: the PageRank scores are
the (dominant) eigenvector of the Google matrix, and we find them with
power iteration — repeatedly multiplying a vector by the matrix until
it stops changing.

Graph used here: a small synthetic web of 8 pages (A–H) built with a
fixed seed so the run is reproducible. One page (G) is a "dangling
node" — it links to nobody — which is the classic edge case PageRank
has to handle. The scores are cross-checked against NumPy's own
eigenvector computation, and the whole thing is timed.

Run:
    python3 pagerank.py
Outputs:
    ranks.svg        — bar chart of the final PageRank scores
    convergence.svg  — how fast power iteration converged (log scale)
"""

import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(24)

# ---------------------------------------------------------------------------
# 1. Build a small synthetic web (8 pages, labelled A..H)
# ---------------------------------------------------------------------------
PAGES = ["A", "B", "C", "D", "E", "F", "G", "H"]
N = len(PAGES)

# Adjacency: links[i, j] = 1 means page i links TO page j.
# Page G is a dangling node (no outgoing links) — the classic edge case.
links = np.zeros((N, N), dtype=float)
edges = [
    ("A", "B"), ("A", "C"),
    ("B", "C"), ("B", "D"),
    ("C", "A"), ("C", "D"), ("C", "E"),
    ("D", "E"), ("D", "F"),
    ("E", "F"), ("E", "B"),
    ("F", "C"), ("F", "H"),
    # G: no outgoing links (dangling node)
    ("H", "A"), ("H", "F"),
]
for src, dst in edges:
    links[PAGES.index(src), PAGES.index(dst)] = 1.0

n_links = int(links.sum())
print(f"Web: {N} pages, {n_links} links, dangling nodes: "
      f"{[PAGES[i] for i in range(N) if links[i].sum() == 0]}")

# ---------------------------------------------------------------------------
# 2. Build the Google matrix
# ---------------------------------------------------------------------------
DAMPING = 0.85          # probability a surfer follows a link (vs teleporting)
TOL = 1e-10             # convergence tolerance (L1 change between steps)
MAX_ITER = 200

# Row-stochastic transition matrix S: S[i, j] = P(surfer on i moves to j).
# A dangling node is fixed by pretending it links to every page equally.
out_degree = links.sum(axis=1, keepdims=True)
S = np.where(out_degree > 0, links / np.where(out_degree == 0, 1, out_degree),
             np.ones((1, N)) / N)

# Google matrix G = d * S + (1 - d) / N * 1  (teleportation keeps it
# irreducible + aperiodic, so a unique stationary distribution exists).
G = DAMPING * S + (1.0 - DAMPING) / N * np.ones((N, N))

# ---------------------------------------------------------------------------
# 3. Power iteration: r <- r @ G until r stops changing
# ---------------------------------------------------------------------------
r = np.ones(N) / N                     # start uniform
history = []                           # L1 change per iteration
t0 = time.perf_counter()
for it in range(1, MAX_ITER + 1):
    r_new = r @ G
    change = np.abs(r_new - r).sum()
    history.append(change)
    r = r_new
    if change < TOL:
        break
elapsed = time.perf_counter() - t0

print(f"Power iteration converged in {it} iterations "
      f"({elapsed * 1000:.2f} ms), final L1 change {change:.2e}")
print(f"Scores sum to {r.sum():.12f} (must be 1.0)")

# ---------------------------------------------------------------------------
# 4. Cross-check against NumPy's eigenvector computation
#    (the stationary distribution is the left eigenvector of G for
#    eigenvalue 1, i.e. the right eigenvector of G.T)
# ---------------------------------------------------------------------------
eigvals, eigvecs = np.linalg.eig(G.T)
idx = int(np.argmin(np.abs(eigvals - 1.0)))
eig_rank = np.real(eigvecs[:, idx])
eig_rank = eig_rank / eig_rank.sum()
max_diff = np.abs(r - eig_rank).max()
print(f"Largest eigenvalue found: {eigvals[idx]:.12f} (should be 1.0)")
print(f"Max |power-iteration - eigenvector| difference: {max_diff:.2e}")

# ---------------------------------------------------------------------------
# 5. Report the ranking
# ---------------------------------------------------------------------------
order = np.argsort(-r)
print("\nPageRank ranking (damping = 0.85):")
for rank, i in enumerate(order, start=1):
    print(f"  {rank}. Page {PAGES[i]}: {r[i]:.4f} "
          f"({r[i] * 100:.1f}% of all surfer time)")

print(f"\nMost-linked page by in-degree: "
      f"{PAGES[int(np.argmax(links.sum(axis=0)))]} "
      f"({int(links.sum(axis=0).max())} incoming links)")
print(f"Top PageRank page: {PAGES[order[0]]} — also the most-linked page, "
      f"but rank is not just a link count: page G has NO incoming links "
      f"yet still scores {r[PAGES.index('G')]:.4f}, because the teleport "
      f"term (1 - d) / N = {(1 - DAMPING) / N:.4f} guarantees every page "
      f"some minimum rank.")

# ---------------------------------------------------------------------------
# 6. Plots (SVG — GitHub push rejects binary images)
# ---------------------------------------------------------------------------
plt.rcParams.update({"font.size": 11})

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.bar(PAGES, r, color="#4C72B0", edgecolor="black", linewidth=0.6)
ax.set_xlabel("Page")
ax.set_ylabel("PageRank score")
ax.set_title("PageRank scores — 8-page synthetic web (damping 0.85)")
ax.set_ylim(0, r.max() * 1.15)
for i, v in enumerate(r):
    ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=10)
fig.tight_layout()
fig.savefig("ranks.svg", format="svg")
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.2))
ax.plot(range(1, len(history) + 1), history, marker="o",
        markersize=4, color="#C44E52")
ax.set_yscale("log")
ax.set_xlabel("Iteration")
ax.set_ylabel("L1 change in rank vector (log scale)")
ax.set_title(f"Power iteration convergence (converged in {it} iterations)")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig("convergence.svg", format="svg")
plt.close(fig)

print("\nPlots saved: ranks.svg, convergence.svg")
