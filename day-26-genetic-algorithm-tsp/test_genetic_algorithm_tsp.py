"""Small checks for Day 26. Run: python3 test_genetic_algorithm_tsp.py"""
import numpy as np

from genetic_algorithm_tsp import (
    distance_matrix, make_cities, nearest_neighbour, ordered_crossover,
    route_length, swap_mutation,
)


def main():
    cities = make_cities()
    dist = distance_matrix(cities)
    assert np.allclose(dist, dist.T), "distance matrix must be symmetric"
    assert np.allclose(np.diag(dist), 0), "a city is 0 away from itself"

    # A 3-4-5 triangle: closed loop must be 3 + 4 + 5 = 12.
    tri = np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    assert abs(route_length(np.array([0, 1, 2]), distance_matrix(tri)) - 12) < 1e-9

    rng = np.random.default_rng(0)
    for _ in range(200):
        p1, p2 = rng.permutation(20), rng.permutation(20)
        child = ordered_crossover(p1, p2, rng)
        assert sorted(child.tolist()) == list(range(20)), "OX must keep a valid tour"
        mutated = swap_mutation(child, rng)
        assert sorted(mutated.tolist()) == list(range(20)), "mutation must keep a valid tour"

    nn = nearest_neighbour(dist)
    assert sorted(nn.tolist()) == list(range(20))
    print("All checks passed.")


if __name__ == "__main__":
    main()
