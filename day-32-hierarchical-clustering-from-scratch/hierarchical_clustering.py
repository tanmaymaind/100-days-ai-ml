# Day 32: Hierarchical Clustering from Scratch
# Idea: start with every point in its own small group. Again and again,
# join the two closest groups. Stop when only 3 groups are left.
# This is called agglomerative clustering. "Agglomerative" just means
# joining small things to make bigger things.

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def make_data(seed):
    # 3 round groups of points, 30 points in each group.
    rng = np.random.default_rng(seed)
    centers = [(0, 0), (4, 4), (0, 5)]
    data = []
    labels = []
    for label, (cx, cy) in enumerate(centers):
        points = rng.normal(0, 1.0, size=(30, 2)) + np.array([cx, cy])
        data.append(points)
        labels.extend([label] * 30)
    return np.vstack(data), np.array(labels)


def cluster_distance(data, group_a, group_b, method):
    # Distance between two groups. There are simple ways to measure it:
    # single   = distance of the two closest points
    # complete = distance of the two farthest points
    # average  = average distance of all point pairs
    distances = []
    for i in group_a:
        for j in group_b:
            diff = data[i] - data[j]
            distances.append(np.sqrt(np.sum(diff ** 2)))
    if method == "single":
        return min(distances)
    if method == "complete":
        return max(distances)
    return sum(distances) / len(distances)


def fit(data, n_clusters, method):
    # Start: every point is its own group.
    groups = [[i] for i in range(len(data))]
    merge_distances = []

    while len(groups) > n_clusters:
        # Find the two closest groups.
        best_dist = None
        best_pair = None
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                dist = cluster_distance(data, groups[a], groups[b], method)
                if best_dist is None or dist < best_dist:
                    best_dist = dist
                    best_pair = (a, b)
        a, b = best_pair
        merge_distances.append(best_dist)
        # Join group b into group a, then remove group b.
        groups[a] = groups[a] + groups[b]
        groups.pop(b)

    # Give every point the number of its final group.
    labels = np.zeros(len(data), dtype=int)
    for group_no, group in enumerate(groups):
        for i in group:
            labels[i] = group_no
    return labels, merge_distances


def accuracy(true_labels, pred_labels):
    # Group numbers can be in any order, so for each found group we
    # count its most common true label as correct.
    correct = 0
    for group_no in sorted(set(pred_labels)):
        inside = true_labels[pred_labels == group_no]
        counts = np.bincount(inside)
        correct += counts.max()
    return correct / len(true_labels)


def main():
    data, true_labels = make_data(seed=42)
    print("Points:", len(data), "| true groups: 3")

    results = {}
    for method in ["single", "complete", "average"]:
        pred_labels, merge_distances = fit(data, 3, method)
        score = accuracy(true_labels, pred_labels)
        results[method] = (pred_labels, merge_distances, score)
        sizes = [int(np.sum(pred_labels == g)) for g in range(3)]
        print(method, "| group sizes:", sizes,
              "| accuracy:", round(score, 4))

    # Plot 1: true groups and the groups found by average linkage.
    # Plot 2: merge distance at every join. A big jump means the next
    # join would mix two real groups, so it is a good place to stop.
    pred_labels, merge_distances, score = results["average"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].scatter(data[:, 0], data[:, 1], c=true_labels, s=25)
    axes[0].set_title("True groups")
    axes[1].scatter(data[:, 0], data[:, 1], c=pred_labels, s=25)
    axes[1].set_title("Found groups (average linkage)")
    axes[2].plot(range(1, len(merge_distances) + 1), merge_distances)
    axes[2].set_xlabel("Join number")
    axes[2].set_ylabel("Merge distance")
    axes[2].set_title("Merge distance at each join")
    fig.tight_layout()
    plt.savefig("clusters.svg")
    print("Saved clusters.svg")


if __name__ == "__main__":
    main()
