# Day 34 - Estimate pi with Monte Carlo simulation
# Idea: throw random points in a square. Count how many fall
# inside a circle. From that ratio we can estimate pi.

import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# A point (x, y) is inside the unit circle if x*x + y*y <= 1.
# The square is from -1 to 1 in both x and y, so its area is 4.
# The circle area is pi. So:
# inside / total = pi / 4   ->   pi = 4 * inside / total
def estimate_pi(total_points):
    x = np.random.uniform(-1, 1, total_points)
    y = np.random.uniform(-1, 1, total_points)
    inside = np.sum(x * x + y * y <= 1)
    pi_value = 4 * inside / total_points
    return pi_value, inside


def main():
    np.random.seed(42)

    # Try bigger and bigger sample sizes
    sizes = [100, 500, 1000, 5000, 10000, 50000, 100000]
    results = []

    for size in sizes:
        pi_value, inside = estimate_pi(size)
        error = abs(pi_value - math.pi)
        results.append((size, pi_value, error))
        print(f"points = {size:6d}  inside = {inside:6d}  "
              f"pi = {pi_value:.5f}  error = {error:.5f}")

    print()
    print("Real pi value =", round(math.pi, 5))

    # Make one picture with 2000 points so we can see the circle
    np.random.seed(7)
    x = np.random.uniform(-1, 1, 2000)
    y = np.random.uniform(-1, 1, 2000)
    inside_mask = x * x + y * y <= 1

    folder = os.path.dirname(os.path.abspath(__file__))

    plt.figure(figsize=(6, 6))
    plt.scatter(x[inside_mask], y[inside_mask], s=8, label="inside circle")
    plt.scatter(x[~inside_mask], y[~inside_mask], s=8, label="outside circle")
    plt.axis("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Random points in a square (2000 points)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "points.svg"))
    plt.close()

    # Second picture: how the error goes down with more points
    size_list = [row[0] for row in results]
    error_list = [row[2] for row in results]

    plt.figure(figsize=(7, 4))
    plt.plot(size_list, error_list, marker="o")
    plt.xscale("log")
    plt.xlabel("Number of random points (log scale)")
    plt.ylabel("Error in pi estimate")
    plt.title("More points, smaller error")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "error_vs_points.svg"))
    plt.close()

    print("Saved points.svg and error_vs_points.svg")


if __name__ == "__main__":
    main()
