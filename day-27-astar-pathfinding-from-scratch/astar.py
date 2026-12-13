"""Day 27: A* pathfinding from scratch.

A small grid world with three staggered walls. We compare:
  * BFS (breadth-first search) - explores in every direction equally,
  * A* with a Manhattan-distance heuristic - explores toward the goal,
  * Weighted A* - trusts the heuristic more, trades optimality for speed.

Only the standard library (heapq) plus matplotlib for the plots.
"""

import heapq
import os
from collections import deque

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROWS, COLS = 16, 22
START = (15, 0)   # bottom-left corner
GOAL = (0, 21)    # top-right corner


def build_grid():
    """0 = free cell, 1 = wall. Three vertical walls with staggered gaps."""
    grid = np.zeros((ROWS, COLS), dtype=int)
    grid[5:16, 5] = 1    # wall 1: gap at the top (rows 0-4)
    grid[0:11, 11] = 1   # wall 2: gap at the bottom (rows 11-15)
    grid[5:16, 16] = 1   # wall 3: gap at the top (rows 0-4)
    return grid


def neighbours(cell, grid):
    r, c = cell
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr, nc] == 0:
            yield (nr, nc)


def reconstruct(parent, goal):
    path = [goal]
    while path[-1] in parent:
        path.append(parent[path[-1]])
    return path[::-1]


def bfs(grid, start, goal):
    """Breadth-first search: expands cells in order of distance from start."""
    queue = deque([start])
    parent = {}
    seen = {start}
    expanded = 0
    while queue:
        cell = queue.popleft()
        expanded += 1
        if cell == goal:
            return reconstruct(parent, goal), expanded
        for nxt in neighbours(cell, grid):
            if nxt not in seen:
                seen.add(nxt)
                parent[nxt] = cell
                queue.append(nxt)
    return None, expanded


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(grid, start, goal, weight=1.0):
    """A* search. f(n) = g(n) + weight * h(n).

    g(n) = steps taken from the start to n (known, exact).
    h(n) = Manhattan distance from n to the goal (an estimate that never
           overestimates when weight == 1, so the path stays optimal).
    """
    open_heap = [(weight * manhattan(start, goal), 0, start)]
    parent = {}
    g_score = {start: 0}
    closed = set()
    expanded = 0
    while open_heap:
        _, g, cell = heapq.heappop(open_heap)
        if cell in closed:
            continue
        closed.add(cell)
        expanded += 1
        if cell == goal:
            return reconstruct(parent, goal), expanded
        for nxt in neighbours(cell, grid):
            ng = g + 1
            if ng < g_score.get(nxt, float("inf")):
                g_score[nxt] = ng
                parent[nxt] = cell
                f = ng + weight * manhattan(nxt, goal)
                heapq.heappush(open_heap, (f, ng, nxt))
    return None, expanded


def plot_grid(grid, path, out):
    fig, ax = plt.subplots(figsize=(8, 5.8))
    ax.imshow(grid, cmap="Greys", vmin=0, vmax=1.4)
    rows = [p[0] for p in path]
    cols = [p[1] for p in path]
    ax.plot(cols, rows, color="#d62728", linewidth=2.5, marker="o", markersize=3)
    ax.scatter([START[1]], [START[0]], s=140, color="#2ca02c", zorder=5, label="start")
    ax.scatter([GOAL[1]], [GOAL[0]], s=180, marker="*", color="#ff7f0e", zorder=5, label="goal")
    ax.set_title("A* path through the grid (red), walls in dark grey")
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)


def plot_tradeoff(weights, expanded_list, lengths, out):
    fig, ax1 = plt.subplots(figsize=(7, 4.2))
    ax1.plot(weights, expanded_list, marker="o", color="#1f77b4", label="cells expanded")
    ax1.set_xlabel("heuristic weight w in f = g + w*h")
    ax1.set_ylabel("cells expanded", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(weights, lengths, marker="s", color="#d62728", label="path length (steps)")
    ax2.set_ylabel("path length (steps)", color="#d62728")
    ax1.set_title("Weighted A*: more trust in the heuristic, fewer expansions")
    fig.tight_layout()
    fig.savefig(out, format="svg")
    plt.close(fig)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    grid = build_grid()
    free_cells = int((grid == 0).sum())
    print(f"Grid {ROWS}x{COLS}, free cells: {free_cells}, walls: {int(grid.sum())}")
    print(f"Start {START}, goal {GOAL}, Manhattan distance: {manhattan(START, GOAL)}")

    bfs_path, bfs_expanded = bfs(grid, START, GOAL)
    print(f"\nBFS        : path {len(bfs_path) - 1} steps, expanded {bfs_expanded} cells")

    weights = [1.0, 1.25, 1.5, 2.0, 3.0]
    expanded_list, lengths = [], []
    astar_path = None
    for w in weights:
        path, expanded = astar(grid, START, GOAL, weight=w)
        expanded_list.append(expanded)
        lengths.append(len(path) - 1)
        if w == 1.0:
            astar_path = path
        print(f"A* w={w:<5}: path {len(path) - 1} steps, expanded {expanded} cells")

    saving = 100.0 * (1 - expanded_list[0] / bfs_expanded)
    print(f"\nPlain A* expands {saving:.1f}% fewer cells than BFS "
          f"for the same optimal path length ({lengths[0]} steps).")

    plot_grid(grid, astar_path, os.path.join(here, "grid_path.svg"))
    plot_tradeoff(weights, expanded_list, lengths, os.path.join(here, "weight_tradeoff.svg"))
    print("Saved grid_path.svg and weight_tradeoff.svg")


if __name__ == "__main__":
    main()
