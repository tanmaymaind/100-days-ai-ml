# Day 24 — PageRank from Scratch

The algorithm that made Google famous, built from nothing but NumPy.

## The idea

A page is important if **important pages link to it**. That sounds
circular — and it is, deliberately. Write it as an equation and it
becomes linear algebra: the PageRank scores are the stationary
distribution of a "random surfer" who clicks links at random, and
that distribution is the dominant eigenvector of the **Google matrix**.

The surfer model: at each step, with probability `d = 0.85` the surfer
follows a random outgoing link from the current page; with probability
`1 - d = 0.15` they get bored and **teleport** to a uniformly random
page. Teleportation is what makes the maths work — it guarantees the
chain has one unique stationary distribution no matter how the web
is shaped.

## The maths in brief

From the link graph we build the row-stochastic matrix `S`
(`S[i, j]` = probability of moving from page `i` to page `j`),
then the Google matrix:

```
G = d · S + (1 − d) / N · 1
```

PageRank is the row vector `r` satisfying `r = r · G` with `r` summing
to 1 — the left eigenvector of `G` for eigenvalue 1. We find it by
**power iteration**: start uniform, repeatedly compute `r ← r @ G`
until the change is below `1e-10`. Convergence is geometric with
ratio ≈ `d`, so about 40–50 iterations suffice at `d = 0.85`.

Two classic edge cases are handled in the code:

- **Dangling nodes** — a page with no outgoing links (page G here).
  Its row of `S` is replaced by a uniform distribution: a surfer
  stuck there teleports anywhere.
- **Rank sinks / disconnected pages** — the teleport term gives every
  page a minimum score of `(1 − d) / N`, so no page ever scores zero.

## The experiment

A synthetic web of 8 pages (A–H) and 15 links, fixed seed so the run
is reproducible. Page G is a dangling node. Power iteration is
cross-checked against NumPy's own eigenvector solver
(`np.linalg.eig`).

## Results (measured)

- Power iteration converged in **42 iterations** (0.26 ms), final L1
  change 8.19e-11; scores sum to 1.000000000000.
- Cross-check vs eigenvector: max difference **9.29e-12** — the two
  methods agree to 11 decimal places. Largest eigenvalue found:
  1.000000000000, as theory requires.

| Rank | Page | Score | Share of surfer time |
|------|------|-------|----------------------|
| 1 | C | 0.1993 | 19.9% |
| 2 | F | 0.1740 | 17.4% |
| 3 | E | 0.1334 | 13.3% |
| 4 | D | 0.1317 | 13.2% |
| 5 | B | 0.1278 | 12.8% |
| 6 | A | 0.1178 | 11.8% |
| 7 | H | 0.0949 | 9.5% |
| 8 | G | 0.0210 | 2.1% |

What the numbers teach:

- Page C wins (0.1993) — it has the most incoming links (3) **and**
  they come from well-ranked pages.
- Page G has **zero** incoming links yet still scores 0.0210 — almost
  exactly the teleport floor `(1 − 0.85) / 8 = 0.0188`. Teleportation
  is the only reason G is visible at all.
- The gap between ranks 3–6 is tiny (0.1178–0.1334): in a small web,
  mid-table pages are nearly tied, and small link changes shuffle
  them — ranking is stable at the top, noisy in the middle.

## How to run

```bash
python3 pagerank.py
```

Requires only `numpy` and `matplotlib`. Outputs `ranks.svg`
(bar chart of scores) and `convergence.svg` (log-scale plot of the
L1 change per iteration).

![PageRank scores](ranks.svg)
![Convergence](convergence.svg)

## What I learned

- A circular definition ("important = linked by important pages")
  is not a bug — it is an eigenvector problem, and power iteration
  solves it with a few dozen matrix–vector products.
- The damping factor is doing two jobs at once: it models real
  surfer behaviour *and* it guarantees convergence by making the
  matrix irreducible and aperiodic.
- Verifying a from-scratch algorithm against a library solver
  (`np.linalg.eig`) is the cheapest correctness test there is —
  here it agreed to 1e-11.
