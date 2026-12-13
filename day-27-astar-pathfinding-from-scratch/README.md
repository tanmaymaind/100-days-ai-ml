# Day 27 — A* Pathfinding from Scratch

## The idea

A robot (or a game character, or a delivery app) sits on a grid and must reach
a goal cell without walking through walls. The naive way is **breadth-first
search (BFS)**: explore outward from the start in every direction equally,
like ripples in a pond. BFS guarantees the shortest path, but it wastes time
exploring cells that are clearly heading away from the goal.

**A\*** (pronounced "A-star") fixes that with a *heuristic* — an educated
guess of how far each cell still is from the goal. It always expands the cell
that looks most promising overall, so the search leans toward the goal instead
of spreading everywhere.

## The maths in brief

For each cell `n`, A* computes

```
f(n) = g(n) + h(n)
```

- `g(n)` — the exact number of steps already taken from the start to `n`.
- `h(n)` — the *heuristic*: here the **Manhattan distance** to the goal,
  `|row difference| + |column difference|`. On a grid where you can only move
  up/down/left/right, this never overestimates the true remaining distance
  (walls can only make the real path longer). A heuristic that never
  overestimates is called **admissible**, and admissibility is exactly what
  guarantees A* returns an optimal (shortest) path.
- `f(n)` — the estimated total path length through `n`. A min-heap (priority
  queue) always hands us the cell with the smallest `f` next.

**Weighted A\*** uses `f(n) = g(n) + w * h(n)` with `w > 1`: it trusts the
guess more than the known cost, so it beelines for the goal. The guarantee
weakens to "path length ≤ w × optimal", but in exchange it usually expands far
fewer cells. This project measures that trade-off.

## The setup

A 16×22 grid (319 free cells, 33 wall cells) with three staggered vertical
walls. The start is the bottom-left corner `(15, 0)`, the goal the top-right
corner `(0, 21)`. The Manhattan distance is 36, but the walls force detours, so
the true shortest path is longer.

## How to run

```bash
python3 astar.py
```

Needs only `numpy` and `matplotlib` (for the two SVG plots). Everything else
is the Python standard library (`heapq`, `collections.deque`).

## Results (measured)

| Method | Path length (steps) | Cells expanded |
|--------|--------------------:|---------------:|
| BFS | 50 | 289 |
| A\* (w = 1.0) | 50 | 224 |
| A\* (w = 1.25) | 50 | 163 |
| A\* (w = 1.5) | 50 | 163 |
| A\* (w = 2.0) | 52 | 162 |
| A\* (w = 3.0) | 52 | 146 |

- Plain A* finds the same optimal 50-step path as BFS while expanding
  **22.5% fewer cells** (224 vs 289). The saving is modest here because the
  staggered walls repeatedly force the path *away* from the goal, where the
  Manhattan heuristic is misleading.
- A small weight (w = 1.25) is the sweet spot on this map: still the optimal
  50-step path, but only 163 expansions — 43.6% fewer than BFS.
- Pushing to w = 3.0 expands just 146 cells (about half of BFS) but the path
  grows to 52 steps — 4% longer than optimal, well inside the w × optimal
  bound. That is the classic speed-vs-optimality trade-off, measured.

![A* path through the grid](grid_path.svg)

![Weighted A* trade-off](weight_tradeoff.svg)

## What I learned

- A heuristic is only as good as its fit to the map: Manhattan distance is
  perfect on an open grid, but walls that force detours make it optimistic,
  and A* then explores cells it later abandons.
- Admissibility (`h` never overestimates) is the whole optimality guarantee —
  break it deliberately with a weight and you buy speed with path quality.
- The priority queue is the engine: A* is basically Dijkstra/BFS where the
  queue order changes from "closest to start" to "closest to start + guessed
  distance to goal".
