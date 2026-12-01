# Day 15 — DBSCAN Clustering from Scratch

Density-based clustering with NumPy only — no scikit-learn.

## The idea

K-Means (Day 2) assumes clusters are round blobs and forces every point
into one. DBSCAN asks a local question instead: *"is this point in a dense
neighbourhood?"* Points in dense regions grow into clusters of **any
shape**; points in sparse regions are labelled **noise** and left alone.
It also finds the number of clusters by itself — you never tell it `k`.

## The maths (brief)

Two knobs: `eps` (neighbourhood radius) and `min_samples` (density
threshold). For a point `p`, `N_eps(p)` = points within distance `eps`.

- **Core point:** `|N_eps(p)| >= min_samples`
- **Border point:** not core, but within `eps` of a core point
- **Noise point:** neither — no dense neighbourhood nearby

A cluster is all points *density-reachable* from a core point: start at an
unvisited core point, pull in every point within `eps`, and keep expanding
from each new core point reached (a breadth-first walk through the
neighbourhood graph). Border points join whichever cluster reaches them
first; noise stays unassigned (label `-1`).

**Silhouette score** (to judge the result): for point `i`, `a(i)` = mean
distance to its own cluster, `b(i)` = smallest mean distance to any other
cluster; `s(i) = (b − a) / max(a, b)`. Near +1 = well clustered, near 0 =
on a border, negative = probably in the wrong cluster. Noise points are
excluded.

## The data

Two moons — 300 points in two interleaving crescents (seed 42) — plus 20
uniform background points, so there is genuine noise to find. K-Means with
`k=2` cannot split moons cleanly; DBSCAN can.

## How to run

```bash
python3 dbscan.py
```

Outputs `clusters.svg` and `eps_sensitivity.svg`.

## Results (measured, seed 42)

With `eps=0.15`, `min_samples=5`, on 320 points:

| Metric | Value |
|--------|-------|
| Clusters found | **2** (sizes 156 and 153) |
| Noise points | **11** of 320 |
| Silhouette score | **0.3188** |

The silhouette is modest — expected for crescents, where points on the
inner curve sit close to the *other* cluster — but the two moons are
recovered exactly, and 11 of the 20 scattered background points are called
noise (the other 9 happened to land near a moon).

**The `eps` sweep tells the real story** (`eps_sensitivity.svg`):

| `eps` | Clusters | Noise |
|-------|----------|-------|
| 0.050 | 9 | 227 |
| 0.075 | 19 | 85 |
| 0.100 | 10 | 24 |
| 0.125–0.350 | **2** | 13 → 6 |
| 0.375 | 1 | 5 |

Too small an `eps` shatters the moons into fragments; too large merges
them into one blob. There is a wide stable plateau (`0.125–0.350`) where
the answer is 2 clusters — that plateau is how you know the clustering is
real and not a parameter accident.

## What I learned

- Density, not distance-to-a-centre, is what defines a cluster when shapes
  are not round — DBSCAN finds crescents K-Means cannot.
- Noise handling is a feature, not a failure mode: labelling 11 stray
  points as noise is more honest than forcing them into a cluster.
- `eps` is the sensitive knob; a sweep that shows a stable plateau is the
  cheapest sanity check that the result means something.
- The implementation is O(n²) in memory (full distance matrix) — fine for
  320 points, but real DBSCAN uses a spatial index for large data.

![DBSCAN clusters on two moons](clusters.svg)

![DBSCAN sensitivity to eps](eps_sensitivity.svg)
