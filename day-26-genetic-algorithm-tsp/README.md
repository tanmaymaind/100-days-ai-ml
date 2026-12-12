# Day 26 — Genetic Algorithm for the Travelling Salesman Problem

## The idea

A delivery rider must visit 20 cities exactly once and return to the start.
Which order gives the shortest total trip? This is the **Travelling
Salesman Problem (TSP)**. With 20 cities there are 19!/2 ≈ 6 × 10^16
possible routes — far too many to check one by one.

A **genetic algorithm (GA)** borrows from evolution: keep a *population* of
candidate routes, let the shorter ones "reproduce" more often, mix two
parent routes into a child (**crossover**), add small random changes
(**mutation**), and repeat for many **generations**. Good route fragments
spread through the population, so routes get shorter over time — without
ever guaranteeing the true optimum.

## The maths in brief

- A route is a permutation π of the cities. Its cost is the closed-loop
  length `L(π) = Σ d(πᵢ, πᵢ₊₁)`, with the last city connecting back to the
  first. Lower is better, so fitness = −L.
- **Tournament selection:** pick 3 routes at random, keep the shortest as a
  parent. Short routes win more tournaments, but weak routes still get a
  chance, which keeps diversity alive.
- **Ordered crossover (OX):** copy a slice of parent 1 into the child, then
  fill the empty slots with the remaining cities in parent 2's order. This
  always produces a valid tour (every city exactly once) — a naive mix
  would duplicate cities.
- **Swap mutation:** with probability 0.15, swap two cities in the child.
  This explores orders crossover alone cannot reach.
- **Elitism:** the 2 best routes are copied unchanged each generation, so
  the best length can never get worse.

Baseline for comparison: the greedy **nearest-neighbour** route (always go
to the closest unvisited city). It is fast but myopic — it can paint itself
into a corner and pay for one very long leg at the end.

## How to run

```bash
python3 genetic_algorithm_tsp.py   # numpy + matplotlib only
python3 test_genetic_algorithm_tsp.py
```

Cities are drawn uniformly in a 100×100 square with seed 42; the GA uses
seed 7, population 200, 300 generations. Outputs: `best_route.svg` (the
winning tour) and `evolution.svg` (best and mean length per generation).

## Measured results

```
Generation 0 best route length : 812.26
Nearest-neighbour baseline     : 403.31
GA best route length           : 341.58
Improvement over baseline      : 15.3% shorter
Best route: [12, 8, 13, 17, 7, 16, 4, 18, 19, 14, 2, 5, 6, 3, 15, 11, 1, 9, 0, 10]
```

The best random route in generation 0 was 812.26 units; after 300
generations the GA found 341.58 — less than half. It also beat the greedy
nearest-neighbour baseline (403.31) by 15.3%, which shows the value of
looking at whole routes instead of one greedy step at a time.

Honest limits: a GA is a heuristic, not a proof. 341.58 is the best route
*found*, not a proven optimum, and a different seed can find a slightly
different length. More generations or a larger population usually helps a
little, with diminishing returns — try `GENERATIONS = 1000` and see.
