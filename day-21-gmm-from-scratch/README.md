# Day 21 — Gaussian Mixture Model from Scratch (NumPy only)

**Topic:** Unsupervised learning — soft clustering with the EM algorithm,
full-covariance Gaussians, log-likelihood, responsibilities.

## The idea

Day 2's K-Means assigns every point to exactly one cluster and assumes
clusters are round. A Gaussian Mixture Model (GMM) is the probabilistic
upgrade:

1. **Soft assignments:** each point belongs to every component with a
   probability (its *responsibility*), so points in the overlap between two
   blobs are honestly "60% this cluster, 40% that one" instead of being
   forced into one.
2. **Elliptical clusters:** each component has its own full covariance
   matrix, so a stretched, tilted blob is modelled as it is — K-Means
   would have to chop it up.
3. **A real objective:** the model maximises the log-likelihood of the
   data, so you can watch it improve and know when it has converged.

The **EM algorithm** fits it by alternating two steps:

- **E-step:** for every point, compute responsibilities
  `r[n, k] ∝ w_k · N(x_n | μ_k, Σ_k)` — how much each component
  "claims" the point. Done with the log-sum-exp trick for stability.
- **M-step:** re-estimate each component from its weighted points —
  `μ_k` is the responsibility-weighted mean, `Σ_k` the weighted
  covariance, `w_k` the mean responsibility. A tiny `1e-6` ridge keeps
  covariances invertible.

EM is guaranteed to never decrease the log-likelihood, so the curve can
only climb — the plot below is the proof.

## The data

Synthetic, fixed seed (`SEED = 21`): 300 points from three 2-D Gaussians
with known means, covariances and weights (0.40 / 0.35 / 0.25), so the
recovered parameters can be checked against the truth.

## How to run

```bash
python3 gmm.py
```

NumPy + matplotlib only. Runs in ~2 s. Outputs `clusters.svg` and
`loglikelihood.svg`.

## Measured results

| Metric | Value |
|---|---|
| EM iterations to converge | 98 (tol 1e-6) |
| Initial log-likelihood | −1422.65 |
| Final log-likelihood | **−1074.68** |
| Clustering accuracy (best label permutation) | **0.9733** (292/300) |
| Mean max-responsibility (assignment confidence) | 0.9635 |
| Fitted weights | 0.392 / 0.275 / 0.333 (true: 0.40 / 0.35 / 0.25) |

Recovered means vs the true ones (components matched by position):

| Component | Fitted mean | True mean |
|---|---|---|
| 1 | (0.15, 0.06) | (0.0, 0.0) |
| 2 | (2.04, 4.70) | (2.0, 4.5) |
| 3 | (4.41, 1.15) | (4.5, 1.0) |

The fitted covariance of component 1, `[[0.99, 0.52], [0.52, 0.74]]`,
is close to the true `[[1.0, 0.6], [0.6, 1.0]]` — including the
off-diagonal correlation, which K-Means could never represent. The 8
misclassified points (2.7%) all sit in the overlap between blobs, where
even the true model is genuinely uncertain — the mean responsibility
there is well below the overall 0.96.

## Plots

![Fitted clusters with 2-sigma ellipses](clusters.svg)

![EM log-likelihood vs iteration](loglikelihood.svg)

## What I learned

- EM is just "guess the assignments, then fit to them, repeat" — and the
  log-likelihood curve proves it works: it climbs monotonically from
  −1422 to −1075 and then flattens.
- The log-sum-exp trick matters: computing responsibilities in raw
  probability space underflows, and even the log-likelihood itself needs
  care — a broadcasting slip in my first version (a `(n,1)` max added to
  a `(n,)` vector) silently produced a plausible-looking but wrong
  −467,406. Sanity-checking the per-point scale caught it.
- Soft clustering is honest about uncertainty: the model says *how
  sure* it is per point, and the points it gets wrong are exactly the
  ones with low responsibility — the model knows what it doesn't know.
