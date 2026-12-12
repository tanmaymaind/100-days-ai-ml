"""Day 26: Genetic Algorithm for the Travelling Salesman Problem, from scratch.

20 cities are placed at random (fixed seed). A route is a permutation of the
cities; its cost is the total closed-loop distance. A genetic algorithm
evolves a population of routes with tournament selection, ordered crossover
(OX), swap mutation and elitism. A nearest-neighbour route is the baseline.
Only NumPy + matplotlib are used.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_CITIES = 20
POP_SIZE = 200
GENERATIONS = 300
MUTATION_RATE = 0.15   # probability a child gets one swap mutation
ELITE = 2              # best routes copied unchanged each generation


def make_cities(seed=42):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 100, size=(N_CITIES, 2))


def distance_matrix(cities):
    diff = cities[:, None, :] - cities[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def route_length(route, dist):
    """Closed-loop length: last city connects back to the first."""
    return float(dist[route, np.roll(route, -1)].sum())


def nearest_neighbour(dist, start=0):
    unvisited = set(range(len(dist))) - {start}
    route, current = [start], start
    while unvisited:
        nxt = min(unvisited, key=lambda c: dist[current, c])
        route.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    return np.array(route)


def tournament(population, lengths, rng, k=3):
    """Pick k routes at random, return the shortest one."""
    contenders = rng.integers(0, len(population), size=k)
    return population[contenders[np.argmin(lengths[contenders])]]


def ordered_crossover(p1, p2, rng):
    """OX: copy a slice of p1, fill the rest in p2's order (keeps a valid tour)."""
    n = len(p1)
    a, b = sorted(rng.integers(0, n, size=2))
    child = np.full(n, -1)
    child[a:b + 1] = p1[a:b + 1]
    taken = set(child[a:b + 1].tolist())
    fill = [c for c in p2 if c not in taken]
    pos = 0
    for i in range(n):
        if child[i] == -1:
            child[i] = fill[pos]
            pos += 1
    return child


def swap_mutation(route, rng):
    child = route.copy()
    i, j = rng.integers(0, len(route), size=2)
    child[i], child[j] = child[j], child[i]
    return child


def run_ga(dist, seed=7):
    rng = np.random.default_rng(seed)
    n = len(dist)
    population = np.array([rng.permutation(n) for _ in range(POP_SIZE)])
    best_hist, mean_hist = [], []
    for _ in range(GENERATIONS):
        lengths = np.array([route_length(r, dist) for r in population])
        best_hist.append(lengths.min())
        mean_hist.append(lengths.mean())
        order = np.argsort(lengths)
        new_pop = [population[i] for i in order[:ELITE]]
        while len(new_pop) < POP_SIZE:
            p1 = tournament(population, lengths, rng)
            p2 = tournament(population, lengths, rng)
            child = ordered_crossover(p1, p2, rng)
            if rng.random() < MUTATION_RATE:
                child = swap_mutation(child, rng)
            new_pop.append(child)
        population = np.array(new_pop)
    lengths = np.array([route_length(r, dist) for r in population])
    best = population[np.argmin(lengths)]
    return best, float(lengths.min()), np.array(best_hist), np.array(mean_hist)


def plot_route(cities, route, length, nn_length):
    closed = np.append(route, route[0])
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(cities[closed, 0], cities[closed, 1], "-o", ms=5, lw=1.5)
    for i, (x, y) in enumerate(cities):
        ax.annotate(str(i), (x, y), fontsize=8, xytext=(3, 3),
                    textcoords="offset points")
    ax.set_title(f"Best GA route: {length:.1f} units "
                 f"(nearest-neighbour baseline: {nn_length:.1f})")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "best_route.svg"))
    plt.close(fig)


def plot_evolution(best_hist, mean_hist):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(mean_hist, label="population mean", alpha=0.7)
    ax.plot(best_hist, label="best in generation")
    ax.set_xlabel("generation"); ax.set_ylabel("route length")
    ax.set_title("Genetic algorithm: route length over generations")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "evolution.svg"))
    plt.close(fig)


def main():
    cities = make_cities()
    dist = distance_matrix(cities)

    nn_route = nearest_neighbour(dist)
    nn_length = route_length(nn_route, dist)

    best, best_length, best_hist, mean_hist = run_ga(dist)

    print(f"Cities: {N_CITIES}, population: {POP_SIZE}, generations: {GENERATIONS}")
    print(f"Generation 0 best route length : {best_hist[0]:.2f}")
    print(f"Nearest-neighbour baseline     : {nn_length:.2f}")
    print(f"GA best route length           : {best_length:.2f}")
    print(f"Improvement over baseline      : "
          f"{100 * (nn_length - best_length) / nn_length:.1f}% shorter")
    print(f"Best route: {best.tolist()}")

    plot_route(cities, best, best_length, nn_length)
    plot_evolution(best_hist, mean_hist)
    print("Saved best_route.svg and evolution.svg")


if __name__ == "__main__":
    main()
