"""Checks for the Day 27 A* implementation. Run: python3 test_astar.py"""

from astar import GOAL, START, astar, bfs, build_grid, manhattan


def check_path(path, grid):
    assert path[0] == START and path[-1] == GOAL
    for r, c in path:
        assert grid[r, c] == 0, f"path walks through a wall at {(r, c)}"
    for a, b in zip(path, path[1:]):
        assert manhattan(a, b) == 1, f"non-adjacent step {a} -> {b}"


def main():
    grid = build_grid()

    bfs_path, bfs_expanded = bfs(grid, START, GOAL)
    check_path(bfs_path, grid)

    # Plain A* must match the BFS optimum and expand no more cells.
    path, expanded = astar(grid, START, GOAL, weight=1.0)
    check_path(path, grid)
    assert len(path) == len(bfs_path), "A* (w=1) path is not optimal"
    assert expanded <= bfs_expanded, "A* expanded more cells than BFS"

    # Weighted A* may be suboptimal, but never worse than w x optimal.
    for w in (1.25, 1.5, 2.0, 3.0):
        path, _ = astar(grid, START, GOAL, weight=w)
        check_path(path, grid)
        assert len(path) - 1 <= w * (len(bfs_path) - 1)

    # Manhattan distance is admissible here: it underestimates the true path.
    assert manhattan(START, GOAL) <= len(bfs_path) - 1

    print("All Day 27 A* checks passed.")


if __name__ == "__main__":
    main()
